from typing import List

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from core.schemas import AnswerSource


class RAGAnswerGenerator:
    """
    Generates grounded answers using a Groq-hosted LLM.
    """

    def __init__(
        self,
        api_key: str,
        model_name: str = "llama3-70b-8192",
        temperature: float = 0.2,
    ):
        self.llm = ChatGroq(
            api_key=api_key,
            model=model_name,
            temperature=temperature,
        )

    def generate_answer(
        self,
        question: str,
        context: str,
        sources: List[AnswerSource],
    ) -> str:
        """
        Generates a citation-aware answer grounded in provided context.
        """

        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(question, context, sources)

        response = self.llm(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )

        return response.content

    @staticmethod
    def _build_system_prompt() -> str:
        """
        Defines the global behavior of the assistant.
        """
        return (
            "You are an enterprise-grade AI assistant.\n"
            "Answer the user's question using ONLY the provided context.\n"
            "Do NOT use external knowledge.\n"
            "If the answer is not present in the context, say so explicitly.\n"
            "Cite sources clearly at the end of the answer.\n"
        )

    @staticmethod
    def _build_user_prompt(
        question: str,
        context: str,
        sources: List[AnswerSource],
    ) -> str:
        """
        Builds the user prompt including context and citation instructions.
        """

        citation_instructions = "\n".join(
            f"- {source.format_citation()}" for source in sources
        )

        return f"""
Question:
{question}

Context:
{context}

Available Sources:
{citation_instructions}

Instructions:
- Use only the Context section to answer.
- Do not hallucinate facts.
- End your answer with a 'Sources' section listing the references you used.
"""
