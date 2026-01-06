from collections import defaultdict
from typing import Dict, List, Tuple

from core.schemas import DocumentChunk, AnswerSource, SourceType


class DocumentSummary:
    """
    Represents a summarized view of a single document.
    """

    def __init__(
        self,
        title: str,
        source_type: SourceType,
        summary: str,
        source: AnswerSource,
    ):
        self.title = title
        self.source_type = source_type
        self.summary = summary
        self.source = source


class TopNDocumentSummarizer:
    """
    Produces concise summaries of the top-N most relevant documents
    based on retrieved document chunks.
    """

    def __init__(self, top_n: int):
        self.top_n = top_n

    def summarize(
        self,
        chunks: List[DocumentChunk],
    ) -> List[DocumentSummary]:
        """
        Generates summaries for the top-N documents.
        """

        # -----------------------------
        # 1. Group chunks by document
        # -----------------------------
        grouped_chunks: Dict[str, List[DocumentChunk]] = defaultdict(list)

        for chunk in chunks:
            grouped_chunks[chunk.parent_source_id].append(chunk)

        # -----------------------------------------
        # 2. Rank documents by chunk frequency
        # -----------------------------------------
        ranked_documents: List[Tuple[str, List[DocumentChunk]]] = sorted(
            grouped_chunks.items(),
            key=lambda item: len(item[1]),
            reverse=True,
        )

        summaries: List[DocumentSummary] = []

        # -----------------------------------------
        # 3. Build summaries for top-N documents
        # -----------------------------------------
        for _, doc_chunks in ranked_documents[: self.top_n]:
            title = doc_chunks[0].title
            source_type = doc_chunks[0].source_type

            summary_text = self._build_summary(doc_chunks)

            source = AnswerSource(
                source_type=SourceType(source_type),
                title=title,
                reference=f"{len(doc_chunks)} relevant chunks",
                snippet=summary_text[:200],
            )

            summaries.append(
                DocumentSummary(
                    title=title,
                    source_type=source_type,
                    summary=summary_text,
                    source=source,
                )
            )

        return summaries

    @staticmethod
    def _build_summary(chunks: List[DocumentChunk]) -> str:
        """
        Builds a concise summary from document chunks.
        """

        unique_sentences = []
        seen = set()

        for chunk in chunks:
            for sentence in chunk.content.split(". "):
                normalized = sentence.strip().lower()
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    unique_sentences.append(sentence.strip())

                if len(unique_sentences) >= 5:
                    break

            if len(unique_sentences) >= 5:
                break

        return ". ".join(unique_sentences) + "."
