# LangChain / LangGraph port — REC multi-agent ecosystem

[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2.x-orange)](https://langchain-ai.github.io/langgraph/)

> **Honest framing**: I run a 6+ subagent ecosystem in production for Rivas Esports Club, built directly on the **Anthropic SDK + Claude Code subagents + MCP servers**. This repo is a focused **port of two of those workflows to LangChain and LangGraph** as a framework-learning exercise. It is not the production system — the production system uses different primitives. The point is to demonstrate that I can pick up the LangChain/LangGraph API quickly and that the underlying concepts (chains, RAG, multi-agent orchestration, tool use, human-in-the-loop) are not new to me.

---

## What this repo demonstrates

| Demo | Concept | LangChain / LangGraph features |
|------|---------|--------------------------------|
| `src/basic_chain.py` | Prompt → LLM → structured output | `ChatAnthropic`, `ChatPromptTemplate`, `PydanticOutputParser`, LCEL piping |
| `src/rag_brand_assistant.py` | RAG over REC brand knowledge | `RecursiveCharacterTextSplitter`, `HuggingFaceEmbeddings`, FAISS vector store, `create_retrieval_chain` |
| `src/multi_agent_director.py` | Director + 2 specialist agents with shared state | `langgraph.StateGraph`, conditional edges, tool-calling agents, human-in-the-loop interrupt |

Each demo runs standalone. Each is < 150 lines. Each has a docstring at the top explaining what it ports from the production system and why.

## Production reference (what is being ported)

The production system orchestrates 6+ specialist subagents around content production for an esports club:

- `brand-reader` — reads brand bible, exports brand context pack
- `inspiration-analyzer` — pulls visual/copy references from moodboards
- `social-design-director` — turns brief + brand pack into social-piece spec (HTML / Pencil)
- `design-qa` — pass/fail audit of finished pieces against brand
- `competitor-intel` — monitors other esports clubs and gaming brands
- A coordinator agent dispatches work and gates outputs to a human reviewer before publishing

The two pieces ported here are the **brand-reader RAG retrieval** (used as a tool by other agents) and the **director-coordinator multi-agent flow** (the orchestration layer).

## Architecture diagram (LangGraph port)

```
                ┌────────────────────────────┐
                │  director (LangGraph node) │
                └──────────────┬─────────────┘
                               │
                ┌──────────────┴──────────────┐
                │ route by detected intent    │
                └──────┬───────────────┬──────┘
                       │               │
              ┌────────▼──────┐  ┌─────▼─────────────┐
              │ brand_reader  │  │ social_designer   │
              │ (RAG agent)   │  │ (drafting agent)  │
              └────────┬──────┘  └─────┬─────────────┘
                       │               │
                       └───────┬───────┘
                               │
                  ┌────────────▼────────────┐
                  │ human_review (interrupt)│
                  └────────────┬────────────┘
                               │
                  ┌────────────▼────────────┐
                  │  END / loop back        │
                  └─────────────────────────┘
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env        # then fill in ANTHROPIC_API_KEY
```

## Run

```bash
python src/basic_chain.py
python src/rag_brand_assistant.py
python src/multi_agent_director.py
```

The first call to `rag_brand_assistant.py` will download a small sentence-transformer model (~80 MB) for local embeddings. No external vector DB needed — everything runs in-memory with FAISS.

## Example output

Illustrative runs against the bundled `data/rec_brand_sample.md` (Castilian Spanish, as in the production brand system).

**`basic_chain.py`** — prompt → structured `Headline` (Pydantic):

```
Headline: ¿Listo para competir en el equipo junior de Valorant?
Hook:     pregunta
Why:      Abre con una pregunta directa que interpela a las familias y crea expectativa.
```

**`rag_brand_assistant.py`** — RAG retrieval over the brand bible:

```
Q: ¿Qué palabras están prohibidas al hablar de los jugadores?
A: Según la guía de marca, se evita "chaval", "colega" y "pelear"; se usa
   "juventud/jóvenes", "entrenador cercano" y "competir/superar".

Q: ¿Cuáles son los gates humanos obligatorios antes de publicar?
A: Aaron revisa y ajusta el contenido, y Javier publica como community manager;
   ningún contenido se programa sin esa revisión humana previa.
```

**`multi_agent_director.py`** — LangGraph stream with a human-in-the-loop interrupt:

```
{'director': {'route': 'social_designer'}}
{'social_designer': {'draft': 'Borrador de post: "Abrimos inscripciones..."'}}
{'__interrupt__': (Interrupt(value='Esperando revisión humana (approve/edit)...'),)}
Resuming after human review with 'approve'...
{'human_review': {'status': 'approved'}}
{'END': {...}}
```

> Outputs are representative; exact wording varies with the model. The structure
> (routing, draft, interrupt, resume) is deterministic.

## Tests

Smoke tests verify the modules import and the LangGraph compiles **without an API key**:

```bash
pip install -r requirements.txt
pytest -q
```

## Tested with

- Python 3.11
- `langchain` 0.3.x
- `langchain-anthropic` 0.3.x
- `langgraph` 0.2.x
- `claude-sonnet-4-6` as the underlying model

## What this repo deliberately does **not** try to do

- Recreate the full 6-agent production system (it's a lot of plumbing that adds nothing to the framework demo)
- Hide the gap — I have not deployed a LangChain stack to production. I have deployed an equivalent Anthropic-native stack to production. This repo bridges that gap on the framework side only.
- Use LangChain features I do not understand (no overengineered chains, no exotic retrievers — just the patterns the LangChain docs themselves recommend)

## Why I built this

Several JDs I am applying to (Apeirum, Calls9, LangChain Deployed Engineer, Hugging Face Cloud ML, Logicalis) list LangChain or LangGraph as a requirement or strong preference. Rather than declaring the gap and leaving it abstract, I wanted to show concretely that the conceptual surface is fluent and that the framework-specific learning curve is short.

—
Aaron Escribano García · [LinkedIn](https://www.linkedin.com/in/aaronescribanogar) · [aaron-creative.vercel.app](https://aaron-creative.vercel.app)
