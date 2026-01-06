import re
from abc import ABC, abstractmethod
from typing import List

from core.schemas import BaseDocument


class TextCleaner(ABC):
    """
    Abstract base class for text cleaning steps.
    """

    @abstractmethod
    def clean(self, text: str) -> str:
        pass


class WhitespaceNormalizer(TextCleaner):
    """
    Normalizes excessive whitespace and line breaks.
    """

    def clean(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text)
        return text.strip()


class HeaderFooterRemover(TextCleaner):
    """
    Removes common header/footer noise patterns.
    """

    def clean(self, text: str) -> str:
        patterns = [
            r"Page\s+\d+",
            r"©.*",
            r"All rights reserved.*",
        ]

        for pattern in patterns:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE)

        return text


class NonAsciiCleaner(TextCleaner):
    """
    Removes non-ASCII characters that often originate from OCR.
    """

    def clean(self, text: str) -> str:
        return text.encode("ascii", errors="ignore").decode()


class TextCleaningPipeline:
    """
    Orchestrates multiple text cleaners in sequence.
    """

    def __init__(self, cleaners: List[TextCleaner]):
        self.cleaners = cleaners

    def clean_document(self, document: BaseDocument) -> BaseDocument:
        cleaned_text = document.content

        for cleaner in self.cleaners:
            cleaned_text = cleaner.clean(cleaned_text)

        return BaseDocument(
            source_id=document.source_id,
            source_type=document.source_type,
            title=document.title,
            content=cleaned_text,
            metadata=document.metadata,
        )

    def clean_documents(self, documents: List[BaseDocument]) -> List[BaseDocument]:
        return [self.clean_document(doc) for doc in documents]
            