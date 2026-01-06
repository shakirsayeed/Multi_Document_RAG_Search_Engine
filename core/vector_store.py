from pathlib import Path
from typing import List

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from core.schemas import DocumentChunk
from core.embeddings import EmbeddingProvider


class FAISSVectorStore:
    """
    Encapsulates FAISS index creation, persistence, and loading.
    """

    def __init__(self, embedding_provider: EmbeddingProvider):
        self.embedding_provider = embedding_provider

    def build_index(self, chunks: List[DocumentChunk]) -> FAISS:
        """
        Builds a FAISS index from document chunks.
        """

        documents = [
            Document(
                page_content=chunk.content,
                metadata={
                    "chunk_id": chunk.chunk_id,
                    "source_id": chunk.parent_source_id,
                    "source_type": chunk.source_type.value,
                    "title": chunk.title,
                    **chunk.metadata,
                },
            )
            for chunk in chunks
        ]

        return FAISS.from_documents(documents, self.embedding_provider)

    def save_index(self, index: FAISS, path: Path) -> None:
        """
        Saves FAISS index to disk.
        """
        path.mkdir(parents=True, exist_ok=True)
        index.save_local(str(path))

    def load_index(self, path: Path) -> FAISS:
        """
        Loads FAISS index from disk.
        """
        return FAISS.load_local(
            str(path),
            self.embedding_provider,
            allow_dangerous_deserialization=True,
        )
