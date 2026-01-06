from enum import Enum
from typing import List


class QueryType(str, Enum):
    DOCUMENT = "document"
    WEB = "web"
    HYBRID = "hybrid"


class QueryClassifier:
    """
    Classifies a user query into DOCUMENT, WEB, or HYBRID.
    """

    def __init__(
        self,
        web_keywords: List[str],
        hybrid_keywords: List[str],
    ):
        self.web_keywords = web_keywords
        self.hybrid_keywords = hybrid_keywords

    def classify(self, query: str) -> QueryType:
        """
        Determines the query type based on keyword heuristics.
        """
        query_lower = query.lower()

        # Hybrid has highest priority
        for keyword in self.hybrid_keywords:
            if keyword in query_lower:
                return QueryType.HYBRID

        # Web-only queries
        for keyword in self.web_keywords:
            if keyword in query_lower:
                return QueryType.WEB

        # Default to document-based retrieval
        return QueryType.DOCUMENT
