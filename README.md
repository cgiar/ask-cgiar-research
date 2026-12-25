---
title: Ask CGIAR Research
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: true
license: apache-2.0
short_description: Chat and MCP server to search and cite CGIAR research
tags:
  - mcp
  - mcp-server
  - agriculture
  - food-security
  - retrieval
  - cgiar
---

# Ask CGIAR Research

A public [Model Context Protocol](https://modelcontextprotocol.io) server that lets AI assistants
search **29,556 openly licensed CGIAR research publications** (CC-BY, CC-BY-SA, CC0; English, Spanish,
French, Portuguese) and answer agrifood questions with citations.

**Ask in the browser:** [cgiar-ask-cgiar-research.hf.space](https://cgiar-ask-cgiar-research.hf.space): a chat page
that answers with numbered citations to the source documents (see [Browser chat](#browser-chat)).

**Server URL:** `https://cgiar-ask-cgiar-research.hf.space/mcp` (streamable HTTP, no sign-in)

**Code:** the main copy is the [Hugging Face Space](https://huggingface.co/spaces/CGIAR/ask-cgiar-research),
which runs the service. [github.com/cgiar/ask-cgiar-research](https://github.com/cgiar/ask-cgiar-research) is a
mirror for browsing, issues and installing the plugin.

## Tools

| Tool | What it does |
|---|---|
| `search_cgiar_publications` | Hybrid search (BM25 keyword + multilingual `BAAI/bge-m3` embeddings, reciprocal rank fusion) over ~1.0M passages, with country, region, year, language and full-text filters |
| `get_cgiar_document` | Metadata, abstract and passages around a hit, or the whole document |

## Connect

There are two parts. The **connector** (this MCP server) does the searching and is required. The
**skill** tells Claude how to search, read and cite the results; it is optional but gives better answers.
The skill does nothing without the connector.

**Claude Code, plugin with connector and skill (recommended):**

```bash
claude plugin marketplace add cgiar/ask-cgiar-research
claude plugin install ask-cgiar-research@cgiar
```

**Claude Code, connector only:**

```bash
claude mcp add --transport http cgiar-research https://cgiar-ask-cgiar-research.hf.space/mcp
```

**Claude.ai / Claude Desktop:**
1. Connector (required): go to Customize → Connectors → Add custom connector, paste the server URL,
   and choose no sign-in. Organization accounts may need an admin to allow custom connectors.
2. Skill (recommended): upload [`plugin/ask-cgiar-research-skill.zip`](plugin/ask-cgiar-research-skill.zip)
   under Customize → Skills.

**MCP Registry:** listed in the [official MCP Registry](https://registry.modelcontextprotocol.io) as
`io.github.cgiar/ask-cgiar-research` ([`server.json`](server.json)). To publish a new version, bump `version`
in `server.json` and run the "Publish to MCP Registry" workflow in the GitHub repository.

**Other MCP clients:** add the URL as a remote streamable-HTTP MCP server. The skill is Claude's format;
in other assistants, the text of
[`SKILL.md`](plugin/ask-cgiar-research/skills/ask/SKILL.md) can be pasted into custom instructions instead.

## Browser chat

The page at `/` lets anyone ask questions without their own AI assistant. An open-weight model served
through [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers) (default
`zai-org/GLM-5.3`, billed to the CGIAR organization) runs several searches over the same index, reads
key passages, and writes an answer in the language of the question, citing each claim as [n]. The page
lists the cited sources with their license, plus the other documents it searched. A question costs about
US$0.02 and takes 30 to 60 seconds. Limits: 30 questions per hour per visitor, a daily spending cap, and
up to 6 search rounds per question. The connection guide for AI assistants is at
[`/connect`](https://cgiar-ask-cgiar-research.hf.space/connect).

## Data

The index is built from the CGIAR agrifood research corpus (GARDIAN-indexed CGIAR publications),
restricted to documents whose license allows redistribution: CC-BY 27,771, CC-BY-SA 1,630 and CC0 155.
Of these, 24,779 are full text and 4,777 are abstracts. The text was extracted from PDFs, and tables and
figure text were removed. Each result carries its document's license and source URL; reuse must follow
that license.

Answers generated with this tool are **not official CGIAR positions**. Coverage is uneven: when nothing
is found, that is not evidence that no CGIAR research exists on the topic.

## Privacy and usage data

For reporting, each tool call is logged with:
- the time and the tool;
- the search query after automated removal of personal information (names, emails, phone numbers,
  URLs, ID numbers, precise coordinates);
- the filters, the documents returned and the response time;
- the client application name;
- a session id that rotates daily.

For questions asked on the chat page, the log also holds the question and the generated answer (both
after the same automated removal of personal information), the searches the model ran, the documents
cited and consulted, the model, tokens and cost, and any thumbs-up/down rating.

IP addresses and raw queries are not stored. Logs are kept in a private CGIAR dataset for 24 months,
then deleted automatically. Automated removal is imperfect, so please don't put personal details in
questions.

## Repository layout

```
app.py            MCP server (tools, chat API, pages, /health)
chat.py           browser chat: tool-use loop over the index with an Inference Providers model
search_core.py    hybrid search over SQLite FTS5 + dense vectors
pii.py            query scrubbing before logging
usage_log.py      scrubbed usage logs -> private HF dataset, 24-month retention
static/           chat page (/) and connection guide (/connect), "Field Night" design;
                  fonts/ holds self-hosted Manrope + JetBrains Mono (OFL)
build/            scripts that build the index from the corpus
plugin/           Claude Code plugin + claude.ai skill
```

**Configuration** (Space variables and secrets):

| Name | Purpose |
|---|---|
| `HF_TOKEN` | secret, fine-grained: read `INDEX_REPO`, write `LOG_REPO` |
| `INDEX_REPO` | default `CGIAR/ask-cgiar-research-index` |
| `LOG_REPO` | e.g. `CGIAR/ask-cgiar-research-logs` (private) |
| `RATE_PER_MIN` | default 60 |
| `CHAT_TOKEN` | secret, fine-grained: "Make calls to Inference Providers", for a CGIAR member (default: `HF_TOKEN`) |
| `CHAT_MODEL` | default `zai-org/GLM-5.3`; any Inference Providers chat model with tool calling |
| `CHAT_BILL_TO` | organization billed for inference, default `CGIAR` |
| `CHAT_PER_HOUR` | questions per hour per visitor, default 30 |
| `CHAT_DAILY_USD` | spending cap per UTC day, default 20; the chat pauses when it is reached |

## Contact

Questions and feedback: Jawoo Koo, via the [IFPRI contact form](https://www.ifpri.org/contact-us/).

## Credits

Owned and operated by **CGIAR**. Developed under the **GAIA project**, funded by the **Gates Foundation**
and **UK International Development (FCDO)**, with the support of the **CGIAR Digital Transformation
Accelerator** program. Code licensed under Apache-2.0.
