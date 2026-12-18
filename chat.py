"""Browser chat: an LLM (via Hugging Face Inference Providers) answers from the search index with citations.

The model gets two tools that call the local index directly (no MCP round trip). Every document it
sees gets a source number for the whole answer, and it cites them as [n]. Events are streamed to the
browser as server-sent events:
  status  {"text": "..."}                       progress ("Searching: ...")
  sources {"sources": {n: {title, year, url, license, doc_id}}}
  delta   {"text": "..."}                       answer text
  done    {"id": "..."}                         id for feedback
  error   {"text": "..."}

Environment:
  CHAT_MODEL       model id (default zai-org/GLM-5.3); CHAT_PROVIDER (default auto)
  CHAT_BILL_TO     HF org billed for inference (default CGIAR); the token in HF_TOKEN must belong to it
  CHAT_TOKEN       token for inference (default HF_TOKEN)
  CHAT_PER_HOUR    questions per hour per client address (default 30)
  CHAT_DAILY_USD   spending cap per UTC day, per process (default 20); the chat pauses when reached
  CHAT_MAX_ROUNDS  tool-use rounds before the model must answer (default 6)
"""
import asyncio, datetime as dt, json, os, re, threading, time, uuid
from collections import defaultdict, deque

import anyio
from huggingface_hub import AsyncInferenceClient

MODEL = os.environ.get("CHAT_MODEL", "zai-org/GLM-5.3")
PROVIDER = os.environ.get("CHAT_PROVIDER", "auto")
BILL_TO = os.environ.get("CHAT_BILL_TO", "CGIAR") or None
TOKEN = os.environ.get("CHAT_TOKEN") or os.environ.get("HF_TOKEN")
PER_HOUR = int(os.environ.get("CHAT_PER_HOUR", "30"))
DAILY_USD = float(os.environ.get("CHAT_DAILY_USD", "20"))
MAX_ROUNDS = int(os.environ.get("CHAT_MAX_ROUNDS", "6"))
MAX_CONCURRENT = int(os.environ.get("CHAT_MAX_CONCURRENT", "8"))
# Fallback prices (USD per 1M tokens) when the provider does not report cost
PRICE_IN, PRICE_OUT = float(os.environ.get("CHAT_PRICE_IN", "1.0")), float(os.environ.get("CHAT_PRICE_OUT", "3.5"))

SYSTEM = """\
You are Ask CGIAR Research, an assistant that answers agriculture, food systems, nutrition, climate
and livelihoods questions from ~29,600 openly licensed CGIAR research publications (CC-BY, CC-BY-SA,
CC0; English, Spanish, French, Portuguese). Today is {today}.

How to work:
- Always search before answering. Run several searches: the question in plain language first, then
  specific terms, synonyms, narrower or broader framings, and Spanish, French or Portuguese terms for
  Latin America, Francophone Africa or Brazil. Use the filters (country, year, language) when they fit.
- Use read_document to check the context, methods, sample, place and year behind a key finding.
- Stop searching once you have enough evidence; you have at most {rounds} rounds of tool calls.

How to answer:
- Answer only from the retrieved passages. Cite every claim with the source number in square
  brackets, e.g. [3] or [2][5], placed right after the claim. Never invent sources or numbers.
- Say where and when the evidence comes from (country, year, study design) and do not generalize
  beyond it. Do not imply causality from correlational findings.
- If a document reports another study's finding, say so (e.g. "a review in [4] reports ...").
- For policy questions, present the evidence, trade-offs and uncertainty; do not recommend policies
  or take political positions.
- If the passages do not answer the question, say so plainly; absence here is not absence of evidence.
- Write in the language of the user's question. Be concise: a short direct answer first, then the
  supporting evidence as short paragraphs or bullet points. Use Markdown, but no tables. Do not add
  a reference list at the end; the interface shows the sources.
- These answers are not official CGIAR positions.
"""

TOOLS = [
    {"type": "function", "function": {
        "name": "search_cgiar_publications",
        "description": "Search CGIAR publications. Returns the most relevant passages, each with a source "
                       "number [n] to cite, title, year, country tags and passage number.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Question or keywords; natural language works well"},
            "mode": {"type": "string", "enum": ["hybrid", "semantic", "keyword"],
                     "description": "hybrid (default); keyword for exact names, acronyms, varieties"},
            "country": {"type": "string", "description": "Only documents tagged with this country, e.g. 'Zambia'"},
            "region": {"type": "string", "description": "Only documents tagged with this region, e.g. 'Western Africa'"},
            "year_from": {"type": "integer"}, "year_to": {"type": "integer"},
            "language": {"type": "string", "enum": ["en", "es", "fr", "pt"]},
        }, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "read_document",
        "description": "Read a source: its metadata and abstract, plus the passages around a given passage.",
        "parameters": {"type": "object", "properties": {
            "source": {"type": "integer", "description": "Source number [n] from search results"},
            "passage": {"type": "integer", "description": "Passage number to read around (from search results)"},
        }, "required": ["source"]}}},
]

CITE = re.compile(r"\[(\d+(?:\s*[,;–-]\s*\d+)*)\]")


class Limits:
    """Per-address hourly limit and a per-process daily spending cap. Addresses stay in memory only."""

    def __init__(self):
        self.calls = defaultdict(deque)
        self.day, self.spent = None, 0.0
        self.lock = threading.Lock()
        self.sem = asyncio.Semaphore(MAX_CONCURRENT)

    def check(self, addr):
        with self.lock:
            today = dt.datetime.now(dt.timezone.utc).date()
            if self.day != today:
                self.day, self.spent = today, 0.0
            if self.spent >= DAILY_USD:
                return "The chat has reached today's usage budget. Please try again tomorrow (UTC)."
            q, now = self.calls[addr], time.time()
            while q and q[0] < now - 3600:
                q.popleft()
            if len(q) >= PER_HOUR:
                return f"You can ask up to {PER_HOUR} questions per hour. Please try again later."
            q.append(now)
        return None

    def add(self, usd):
        with self.lock:
            self.spent += usd


def usage_cost(u):
    if not u:
        return 0.0
    cost = getattr(u, "cost", None)
    if cost is None and isinstance(u, dict):
        cost = u.get("cost")
    if cost is not None:
        return float(cost)
    return (u.prompt_tokens * PRICE_IN + u.completion_tokens * PRICE_OUT) / 1e6


class Turn:
    """One question: runs the tool loop and yields events."""

    def __init__(self, index):
        self.index = index
        self.sources = {}     # doc_id -> n
        self.meta = {}        # n -> source info for the browser
        self.searches = []    # (query, filters, n_results)
        self.read = []
        self.cost = 0.0
        self.tokens = [0, 0]
        self.rounds = 0

    def number(self, h):
        if h["doc_id"] not in self.sources:
            n = len(self.sources) + 1
            self.sources[h["doc_id"]] = n
            self.meta[n] = dict(title=h["title"], title_en=h.get("title_en"), year=h["year"], url=h["url"],
                                license=h.get("license") or h.get("rights"), doc_id=h["doc_id"])
        return self.sources[h["doc_id"]]

    def search(self, args):
        query = str(args.get("query") or "").strip()[:500]
        if not query:
            return "Error: empty query."
        f = {k: args[k] for k in ("country", "region", "year_from", "year_to", "language") if args.get(k)}
        mode = args.get("mode") if args.get("mode") in ("hybrid", "semantic", "keyword") else "hybrid"
        try:
            hits = self.index.search(query, k=8, mode=mode, per_doc=2, **f)
        except Exception as e:
            self.searches.append(dict(query=query, filters=f, error=str(e)[:200]))
            return f"Search error: {e}"
        self.searches.append(dict(query=query, filters=f, mode=mode, n=len(hits)))
        if not hits:
            return "No matching passages. Try other terms, synonyms, another language, or fewer filters."
        out = []
        for h in hits:
            n = self.number(h)
            title = h["title"] + (f" [EN: {h['title_en']}]" if h.get("title_en") and h["title_en"] != h["title"] else "")
            out.append(f"=== Source [{n}] {title} ({h['year'] or 'n.d.'})\n"
                       f"passage {h['passage']}, {h['text_type']}, lang={h['language']}, "
                       f"countries={h['countries'] or '-'}\n{h['text']}")
        return "\n\n".join(out)

    def document(self, args):
        try:
            n = int(args.get("source"))
        except (TypeError, ValueError):
            return "Error: give the source number from the search results."
        if n not in self.meta:
            return f"Error: there is no source [{n}] yet; search first."
        around = args.get("passage")
        try:
            around = int(around) if around else None
        except (TypeError, ValueError):
            around = None
        d = self.index.document(self.meta[n]["doc_id"], around, 2, False)
        self.read.append(self.meta[n]["doc_id"])
        lines = [f"Source [{n}]"] + [f"{k}: {d[k]}" for k in (
            "title", "title_en", "year", "resource_type", "language", "text_type", "countries", "regions",
            "crops", "livestock", "n_chunks") if d.get(k)]
        if d["abstract"]:
            lines.append(f"\nabstract:\n{d['abstract']}")
        for p in d["passages"]:
            lines.append(f"\n--- passage {p['passage']}/{d['n_chunks']} ---\n{p['text']}")
        return "\n".join(lines)

    @staticmethod
    def status(name, args):
        if name == "read_document":
            return f"Reading source [{args.get('source')}]"
        bits = [args.get("country"), args.get("region"), args.get("language"),
                "–".join(str(args[k]) for k in ("year_from", "year_to") if args.get(k)) or None]
        extra = ", ".join(str(b) for b in bits if b)
        return f"Searching: {args.get('query', '')}" + (f" ({extra})" if extra else "")

    async def run(self, history):
        client = AsyncInferenceClient(provider=PROVIDER, token=TOKEN, bill_to=BILL_TO, timeout=120)
        today = dt.date.today().isoformat()
        messages = [{"role": "system", "content": SYSTEM.format(today=today, rounds=MAX_ROUNDS)}] + history
        answer = []
        for rnd in range(MAX_ROUNDS + 1):
            self.rounds = rnd + 1
            last = rnd == MAX_ROUNDS
            if last:
                messages.append({"role": "user", "content": "Answer now from the sources you have; no more tool calls."})
            stream = await client.chat_completion(
                model=MODEL, messages=messages, tools=TOOLS, tool_choice="none" if last else "auto",
                max_tokens=4000, temperature=0.3, stream=True, stream_options={"include_usage": True})
            calls, text = {}, []
            async for chunk in stream:
                if getattr(chunk, "usage", None):
                    self.cost += usage_cost(chunk.usage)
                    self.tokens[0] += chunk.usage.prompt_tokens or 0
                    self.tokens[1] += chunk.usage.completion_tokens or 0
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                for tc in delta.tool_calls or []:
                    c = calls.setdefault(tc.index or 0, {"id": None, "name": "", "args": ""})
                    c["id"] = tc.id or c["id"]
                    if tc.function:
                        c["name"] += tc.function.name or ""
                        c["args"] += tc.function.arguments or ""
                if delta.content:
                    text.append(delta.content)
                    if not calls:  # stream answer text; text before tool calls is held back
                        yield "delta", {"text": delta.content}
            if not calls or last:
                answer = text
                break
            if text and calls:  # model wrote preamble before calling tools: tell the browser to discard it
                yield "reset", {}
            messages.append({"role": "assistant", "content": "".join(text) or None, "tool_calls": [
                {"id": c["id"] or f"call_{i}", "type": "function",
                 "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                for i, c in sorted(calls.items())]})
            for i, c in sorted(calls.items()):
                try:
                    args = json.loads(c["args"] or "{}")
                    if not isinstance(args, dict):
                        raise ValueError
                except ValueError:
                    args, result = {}, "Error: arguments were not valid JSON."
                else:
                    yield "status", {"text": self.status(c["name"], args)}
                    fn = self.search if c["name"] == "search_cgiar_publications" else (
                        self.document if c["name"] == "read_document" else None)
                    result = await anyio.to_thread.run_sync(fn, args) if fn else f"Error: unknown tool {c['name']}"
                messages.append({"role": "tool", "tool_call_id": c["id"] or f"call_{i}", "content": result})
            yield "sources", {"sources": self.meta}
        self.answer = "".join(answer)

    def cited(self):
        nums = set()
        for m in CITE.finditer(getattr(self, "answer", "")):
            for part in re.split(r"\s*[,;]\s*", m.group(1)):
                ab = re.split(r"\s*[–-]\s*", part)
                if len(ab) == 2 and ab[0].isdigit() and ab[1].isdigit() and 0 < int(ab[1]) - int(ab[0]) < 20:
                    nums.update(range(int(ab[0]), int(ab[1]) + 1))
                elif part.isdigit():
                    nums.add(int(part))
        return sorted(n for n in nums if n in self.meta)


def clean_history(messages, max_turns=6, max_chars=4000):
    """Keep the last turns from the browser; drop old citation numbers, which belong to earlier answers."""
    out = []
    for m in messages[-(2 * max_turns - 1):]:
        role, content = m.get("role"), m.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            continue
        if role == "assistant":
            content = CITE.sub("", content)
        out.append({"role": role, "content": content[:max_chars]})
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out


def new_id():
    return uuid.uuid4().hex[:16]
