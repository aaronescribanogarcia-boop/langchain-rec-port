"""
Demo 3 — LangGraph multi-agent flow with human-in-the-loop interrupt.

Ports the director-coordinator pattern from the production REC system. The
director receives an incoming brief, classifies intent, routes to either the
brand_reader (for "what does the bible say about X?" questions) or the
social_designer (for "draft a post about X"), and then pauses for human
review before allowing publication.

LangGraph features used:
    - StateGraph with a TypedDict state
    - Conditional edges driven by an LLM-emitted "next" field
    - Tool-calling agent for the social_designer
    - Interrupt-based human gate

Run:
    python src/multi_agent_director.py
"""

from __future__ import annotations

import os
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt


load_dotenv()

Route = Literal["brand_reader", "social_designer", "end"]


class AgentState(TypedDict):
    """Shared state across the graph."""

    messages: Annotated[list[AnyMessage], add_messages]
    route: Route
    draft: str | None


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool
def lookup_brand_rule(topic: str) -> str:
    """Pretend to look up a brand rule. In production this is the RAG retriever
    from rag_brand_assistant.py wired in as a tool. Here it returns a stub so
    the demo runs without spinning up the FAISS index."""
    canned = {
        "tono": "Cercano sin caer en infantil. Prohibido 'chaval' y 'colega'.",
        "hashtags": "#RivasEsports siempre. #JuventudQueCompite en formacion.",
        "color": "Negro mate, blanco hueso, acento cian neon en CTAs.",
    }
    return canned.get(topic.lower(), "Sin regla especifica registrada para ese tema.")


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


def director_node(state: AgentState) -> Command[Route]:
    """Classify the latest user message and decide which specialist runs next."""
    classifier = ChatAnthropic(model="claude-sonnet-4-6", temperature=0.0, max_tokens=20)
    last_human = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )

    prompt = (
        "You are a routing classifier. Reply with exactly one word:\n"
        "  brand_reader  -> the user is asking what the brand bible says\n"
        "  social_designer -> the user is asking to draft / write / propose a post\n"
        "  end -> anything else\n\n"
        f"Message: {last_human}"
    )
    decision = classifier.invoke([HumanMessage(content=prompt)]).content.strip().lower()

    if decision not in {"brand_reader", "social_designer", "end"}:
        decision = "end"
    return Command(update={"route": decision}, goto=decision)


def brand_reader_node(state: AgentState) -> AgentState:
    """Answer brand-bible questions using the lookup tool."""
    model = ChatAnthropic(
        model="claude-sonnet-4-6", temperature=0.0, max_tokens=400
    ).bind_tools([lookup_brand_rule])

    response = model.invoke(
        [
            SystemMessage(
                content=(
                    "Eres el subagente brand_reader. Usa la herramienta "
                    "lookup_brand_rule cuando la pregunta sea sobre una norma "
                    "concreta. Responde siempre en castellano."
                )
            ),
            *state["messages"],
        ]
    )

    # Resolve tool calls in a single step (real production has a loop here).
    if response.tool_calls:
        tool_messages: list[AnyMessage] = [response]
        for call in response.tool_calls:
            output = lookup_brand_rule.invoke(call["args"])
            tool_messages.append(
                AIMessage(content=f"[tool {call['name']} -> {output}]")
            )
        followup = model.invoke([*state["messages"], *tool_messages])
        return {"messages": [response, *tool_messages[1:], followup]}

    return {"messages": [response]}


def social_designer_node(state: AgentState) -> AgentState:
    """Draft a short Instagram post and store it in state['draft']."""
    model = ChatAnthropic(
        model="claude-sonnet-4-6", temperature=0.5, max_tokens=300
    )
    response = model.invoke(
        [
            SystemMessage(
                content=(
                    "Eres el subagente social_designer. Devuelve un borrador "
                    "de post de Instagram en castellano peninsular, maximo 60 "
                    "palabras, con un CTA claro y un hashtag de marca."
                )
            ),
            *state["messages"],
        ]
    )
    return {"messages": [response], "draft": response.content}


def human_review_node(state: AgentState) -> AgentState:
    """Pause the graph and surface the draft for human approval."""
    if state.get("draft"):
        verdict = interrupt(
            {
                "draft_to_review": state["draft"],
                "instructions": "Reply 'approve' to publish, anything else to revise.",
            }
        )
        message = (
            "Aprobado por revisor humano." if verdict == "approve" else "Rechazado, requiere revision."
        )
    else:
        message = "Sin borrador que revisar."
    return {"messages": [AIMessage(content=message)]}


# ---------------------------------------------------------------------------
# Graph wiring
# ---------------------------------------------------------------------------


def build_graph() -> object:
    graph = StateGraph(AgentState)
    graph.add_node("director", director_node)
    graph.add_node("brand_reader", brand_reader_node)
    graph.add_node("social_designer", social_designer_node)
    graph.add_node("human_review", human_review_node)

    graph.add_edge(START, "director")
    graph.add_edge("brand_reader", END)
    graph.add_edge("social_designer", "human_review")
    graph.add_edge("human_review", END)

    # The "end" route from the director short-circuits.
    graph.add_conditional_edges(
        "director",
        lambda state: state["route"],
        {
            "brand_reader": "brand_reader",
            "social_designer": "social_designer",
            "end": END,
        },
    )

    return graph.compile(checkpointer=MemorySaver())


def main() -> None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit("Missing ANTHROPIC_API_KEY in environment")

    app = build_graph()
    config = {"configurable": {"thread_id": "demo-thread"}}

    print("\n--- Run 1: brand-bible question ---")
    for event in app.stream(
        {"messages": [HumanMessage(content="Que tono usamos al hablar de los jugadores?")]},
        config={"configurable": {"thread_id": "demo-thread-a"}},
    ):
        print(event)

    print("\n--- Run 2: drafting flow with human gate ---")
    config_b = {"configurable": {"thread_id": "demo-thread-b"}}
    for event in app.stream(
        {
            "messages": [
                HumanMessage(
                    content="Escribe un post anunciando la apertura de inscripciones al equipo junior de Valorant."
                )
            ]
        },
        config=config_b,
    ):
        print(event)

    print("\nResuming after human review with 'approve'...")
    for event in app.stream(Command(resume="approve"), config=config_b):
        print(event)


if __name__ == "__main__":
    main()
