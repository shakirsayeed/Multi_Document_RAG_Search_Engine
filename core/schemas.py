from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum
import uuid


class SourceType(str, Enum):
    PDF = "pdf"
    TEXT = "text"
    WIKIPEDIA = "wikipedia"
    WEB = "web"


@dataclass(frozen=True)
class BaseDocument:
    """
    Represents a normalized document from any source.
    This is the canonical format used across ingestion, chunking, and retrieval.
    """

    source_id: str
    source_type: SourceType
    title: str
    content: str
    metadata: Dict[str, str] = field(default_factory=dict)

    @staticmethod
    def generate_source_id(prefix: str) -> str:
        """
        Generates a globally unique source identifier.
        """
        return f"{prefix}-{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class DocumentChunk:
    """
    Represents a chunked portion of a BaseDocument.
    Stored inside the vector database with metadata.
    """

    chunk_id: str
    parent_source_id: str
    source_type: SourceType
    title: str
    content: str
    chunk_index: int
    metadata: Dict[str, str] = field(default_factory=dict)

    @staticmethod
    def generate_chunk_id(source_id: str, chunk_index: int) -> str:
        return f"{source_id}-chunk-{chunk_index}"


@dataclass(frozen=True)
class WebSearchResult:
    """
    Represents a single Tavily web search result.
    Treated as a temporary document (not indexed in FAISS).
    """

    source_id: str
    title: str
    snippet: str
    url: str
    metadata: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_tavily_result(cls, title: str, snippet: str, url: str) -> "WebSearchResult":
        return cls(
            source_id=BaseDocument.generate_source_id("web"),
            title=title,
            snippet=snippet,
            url=url,
            metadata={"url": url},
        )


@dataclass(frozen=True)
class AnswerSource:
    """
    Represents a citation used in the final answer.
    """

    source_type: SourceType
    title: str
    reference: str
    snippet: Optional[str] = None

    def format_citation(self) -> str:
        """
        Returns a human-readable citation string.
        """
        if self.source_type == SourceType.WEB:
            return f"[Web] {self.title} ({self.reference})"
        return f"[Doc] {self.title} – {self.reference}"
