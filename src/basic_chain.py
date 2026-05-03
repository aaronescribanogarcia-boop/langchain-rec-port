"""
Demo 1 — LangChain basics: prompt → LLM → structured output.

Ports the lightweight "headline generator" step from the production REC
content pipeline. In production this is one tool of the social-design-director
subagent; here it stands alone as a minimal LCEL pipeline so the LangChain
mechanics are visible end to end.

Run:
    python src/basic_chain.py
"""

from __future__ import annotations

import os
from typing import Literal

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


load_dotenv()


class Headline(BaseModel):
    """Structured headline for an Instagram post."""

    text: str = Field(description="Headline in Castilian Spanish, max 8 words.")
    hook_type: Literal["pregunta", "afirmacion", "dato"] = Field(
        description="Which rhetorical hook category the headline uses."
    )
    rationale: str = Field(
        description="One sentence in Castilian Spanish explaining the choice."
    )


def build_chain() -> object:
    """Compose prompt + model + parser using LangChain Expression Language."""
    parser = PydanticOutputParser(pydantic_object=Headline)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Eres director de copy para un club de esports juvenil. "
                "Tono cercano, sin tecnicismos, sin anglicismos innecesarios. "
                "Castellano peninsular con tildes y signos de apertura. "
                "Devuelve la respuesta en el formato JSON indicado.\n\n"
                "{format_instructions}",
            ),
            (
                "human",
                "Brief del post: {brief}\n"
                "Pilar de marca: {pillar}\n"
                "Audiencia: {audience}\n",
            ),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    model = ChatAnthropic(
        model="claude-sonnet-4-6",
        temperature=0.4,
        max_tokens=400,
    )

    return prompt | model | parser


def main() -> None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise SystemExit("Missing ANTHROPIC_API_KEY in environment")

    chain = build_chain()

    headline: Headline = chain.invoke(
        {
            "brief": "Anunciamos abierta la inscripcion al equipo junior de Valorant para mayores de 14",
            "pillar": "Comunidad y crecimiento",
            "audience": "Familias del municipio interesadas en esports formativos",
        }
    )

    print("Headline:", headline.text)
    print("Hook:    ", headline.hook_type)
    print("Why:     ", headline.rationale)


if __name__ == "__main__":
    main()
