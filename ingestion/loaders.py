from abc import ABC, abstractmethod
from pathlib import Path
from typing import List

from langchain.document_loaders import (
    PyPDFLoader,
    TextLoader,
    WikipediaLoader,
)

from core.schemas import BaseDocument, SourceType


class DocumentLoader(ABC):
    """
    Abstract base class for all document loaders.
    """

    @abstractmethod
    def load(self) -> List[BaseDocument]:
        pass


class PDFDocumentLoader(DocumentLoader):
    """
    Loads PDF files and converts them into BaseDocument objects.
    """

    def __init__(self, pdf_path: Path):
        self.pdf_path = pdf_path

    def load(self) -> List[BaseDocument]:
        loader = PyPDFLoader(str(self.pdf_path))
        pages = loader.load()

        source_id = BaseDocument.generate_source_id("pdf")

        documents = []
        for page in pages:
            documents.append(
                BaseDocument(
                    source_id=source_id,
                    source_type=SourceType.PDF,
                    title=self.pdf_path.name,
                    content=page.page_content,
                    metadata={
                        "page": str(page.metadata.get("page", "")),
                        "file_path": str(self.pdf_path),
                    },
                )
            )

        return documents


class TextDocumentLoader(DocumentLoader):
    """
    Loads text or markdown files.
    """

    def __init__(self, file_path: Path):
        self.file_path = file_path

    def load(self) -> List[BaseDocument]:
        loader = TextLoader(str(self.file_path), encoding="utf-8")
        docs = loader.load()

        source_id = BaseDocument.generate_source_id("text")

        return [
            BaseDocument(
                source_id=source_id,
                source_type=SourceType.TEXT,
                title=self.file_path.name,
                content=doc.page_content,
                metadata={
                    "file_path": str(self.file_path),
                },
            )
            for doc in docs
        ]


class WikipediaDocumentLoader(DocumentLoader):
    """
    Loads Wikipedia pages using LangChain's Wikipedia loader.
    """

    def __init__(self, query: str, language: str = "en"):
        self.query = query
        self.language = language

    def load(self) -> List[BaseDocument]:
        loader = WikipediaLoader(
            query=self.query,
            lang=self.language,
            load_max_docs=1,
        )

        docs = loader.load()
        source_id = BaseDocument.generate_source_id("wiki")

        return [
            BaseDocument(
                source_id=source_id,
                source_type=SourceType.WIKIPEDIA,
                title=doc.metadata.get("title", self.query),
                content=doc.page_content,
                metadata={
                    "source": "wikipedia",
                    "language": self.language,
                    "page_id": str(doc.metadata.get("pageid", "")),
                },
            )
            for doc in docs
        ]


class DocumentIngestionPipeline:
    """
    Orchestrates multiple loaders into a unified ingestion pipeline.
    """

    def __init__(self, loaders: List[DocumentLoader]):
        self.loaders = loaders

    def run(self) -> List[BaseDocument]:
        documents: List[BaseDocument] = []

        for loader in self.loaders:
            documents.extend(loader.load())

        return documents
