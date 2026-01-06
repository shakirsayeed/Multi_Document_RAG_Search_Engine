from typing import List, Tuple

from core.schemas import DocumentChunk, WebSearchResult, AnswerSource, SourceType


class RAGContextBuilder:
    """
    Assembles document and web contexts into a single prompt-ready context.
    """

    def __init__(
        self,
        max_doc_chunks: int,
        max_web_results: int,
    ):
        self.max_doc_chunks = max_doc_chunks
        self.max_web_results = max_web_results

    def build(
        self,
        document_chunks: List[DocumentChunk],
        web_results: List[WebSearchResult],
    ) -> Tuple[str, List[AnswerSource]]:
        """
        Builds the final context string and corresponding answer sources.
        """

        context_sections: List[str] = []
        sources: List[AnswerSource] = []

        # ------------------------
        # Document Context
        # ------------------------
        if document_chunks:
            context_sections.append("### Document Context\n")

            for chunk in document_chunks[: self.max_doc_chunks]:
                context_sections.append(chunk.content)

                sources.append(
                    AnswerSource(
                        source_type=SourceType(chunk.source_type),
                        title=chunk.title,
                        reference=f"Chunk {chunk.chunk_index}",
                        snippet=chunk.content[:200],
                    )
                )

        # ------------------------
        # Web Context
        # ------------------------
        if web_results:
            context_sections.append("\n### Web Context\n")

            for result in web_results[: self.max_web_results]:
                context_sections.append(
                    f"{result.title}\n{result.snippet}"
                )

                sources.append(
                    AnswerSource(
                        source_type=SourceType.WEB,
                        title=result.title,
                        reference=result.url,
                        snippet=result.snippet[:200],
                    )
                )

        final_context = "\n\n".join(context_sections)

        return final_context, sources
