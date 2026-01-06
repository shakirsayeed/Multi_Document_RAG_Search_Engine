from typing import List

from langchain_community.vectorstores import FAISS

from core.schemas import DocumentChunk
from config.settings import settings


class SemanticSearcher:
    """
    Performs semantic similarity search over FAISS index.
    """

    def __init__(self, faiss_index: FAISS):
        self.index = faiss_index

    def search(self, query: str, top_k: int | None = None) -> List[DocumentChunk]:
        """
        Searches the vector store and returns top-K matching chunks.
        """
        k = top_k or settings.top_k_results

        results = self.index.similarity_search(query, k=k)

        chunks: List[DocumentChunk] = []

        for doc in results:
            chunks.append(
                DocumentChunk(
                    chunk_id=doc.metadata["chunk_id"],
                    parent_source_id=doc.metadata["source_id"],
                    source_type=doc.metadata["source_type"],
                    title=doc.metadata["title"],
                    content=doc.page_content,
                    chunk_index=int(doc.metadata.get("chunk_index", 0)),
                    metadata=doc.metadata,
                )
            )

        return chunks
