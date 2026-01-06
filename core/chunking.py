from typing import List

from langchain.text_splitter import RecursiveCharacterTextSplitter

from core.schemas import BaseDocument, DocumentChunk


class DocumentChunker:
    """
    Splits documents into overlapping semantic chunks suitable for vector search.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

    def chunk_document(self, document: BaseDocument) -> List[DocumentChunk]:
        """
        Splits a single BaseDocument into DocumentChunks.
        """

        raw_chunks = self.splitter.split_text(document.content)

        chunks: List[DocumentChunk] = []

        for index, chunk_text in enumerate(raw_chunks):
            chunks.append(
                DocumentChunk(
                    chunk_id=DocumentChunk.generate_chunk_id(
                        document.source_id, index
                    ),
                    parent_source_id=document.source_id,
                    source_type=document.source_type,
                    title=document.title,
                    content=chunk_text,
                    chunk_index=index,
                    metadata={
                        **document.metadata,
                        "chunk_index": str(index),
                    },
                )
            )

        return chunks

    def chunk_documents(self, documents: List[BaseDocument]) -> List[DocumentChunk]:
        """
        Splits multiple documents into chunks.
        """

        all_chunks: List[DocumentChunk] = []

        for document in documents:
            all_chunks.extend(self.chunk_document(document))

        return all_chunks
