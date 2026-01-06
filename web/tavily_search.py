from typing import List

from langchain_community.tools.tavily_search import TavilySearchResults

from core.schemas import WebSearchResult


class TavilyWebSearcher:
    """
    Executes real-time web searches using Tavily.
    """

    def __init__(
        self,
        api_key: str,
        max_results: int = 5,
    ):
        self._tool = TavilySearchResults(
            api_key=api_key,
            max_results=max_results,
        )

    def search(self, query: str) -> List[WebSearchResult]:
        """
        Performs a Tavily web search and normalizes results.
        """

        raw_results = self._tool.run(query)

        results: List[WebSearchResult] = []

        for item in raw_results:
            results.append(
                WebSearchResult.from_tavily_result(
                    title=item.get("title", ""),
                    snippet=item.get("content", ""),
                    url=item.get("url", ""),
                )
            )

        return results
