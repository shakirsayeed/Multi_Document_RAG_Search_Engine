import streamlit as st
from pathlib import Path

from config.settings import settings

from ui.layout import render_header, render_footer
from ui.sidebar import render_sidebar
from ui.chat import render_chat
from ui.evidence import render_evidence

from retrieval.semantic_search import SemanticSearcher
from retrieval.query_router import QueryClassifier, QueryType
from web.tavily_search import TavilyWebSearcher
from rag.context_builder import RAGContextBuilder
from rag.answer_generator import RAGAnswerGenerator
from rag.document_summarizer import TopNDocumentSummarizer
from core.vector_store import FAISSVectorStore
from core.embeddings import HuggingFaceEmbeddingProvider


st.set_page_config(page_title="Hybrid RAG Search", layout="wide")

# -----------------------------
# Header
# -----------------------------
render_header()

# -----------------------------
# Load FAISS Index
# -----------------------------
embedding_provider = HuggingFaceEmbeddingProvider(
    model_name=settings.embedding_model,
    device=settings.embedding_device,
)
vector_store = FAISSVectorStore(embedding_provider)

index_loaded = settings.faiss_index_path.exists()
faiss_index = None

if index_loaded:
    faiss_index = vector_store.load_index(settings.faiss_index_path)

# -----------------------------
# Sidebar
# -----------------------------
use_web = render_sidebar(index_loaded)

# -----------------------------
# Chat Input
# -----------------------------
user_query = render_chat()

if user_query and faiss_index:
    st.session_state.messages.append(
        {"role": "user", "content": user_query}
    )

    # -----------------------------
    # Query Classification
    # -----------------------------
    classifier = QueryClassifier(
        web_keywords=["latest","current","recent","today","news","2024","2025",],
        hybrid_keywords=["compare","difference","vs","trend","evolution","future",],
    )
    query_type = classifier.classify(user_query)

    # -----------------------------
    # Retrieval
    # -----------------------------
    searcher = SemanticSearcher(faiss_index)
    doc_results = searcher.search(user_query)

    web_results = []
    if use_web and query_type in (QueryType.WEB, QueryType.HYBRID):
        tavily = TavilyWebSearcher(
            api_key=settings.tavily_api_key,
            max_results=settings.top_k_results,
        )
        web_results = tavily.search(user_query)

    # -----------------------------
    # Context Assembly
    # -----------------------------
    context_builder = RAGContextBuilder(
        max_doc_chunks=settings.max_context_chunks,
        max_web_results=settings.top_k_results,
    )

    context, sources = context_builder.build(
        document_chunks=doc_results,
        web_results=web_results,
    )

    # -----------------------------
    # Answer Generation
    # -----------------------------
    answer_generator = RAGAnswerGenerator(
        api_key=settings.groq_api_key,
    )

    answer = answer_generator.generate_answer(
        question=user_query,
        context=context,
        sources=sources,
    )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )

    render_evidence(answer, sources)

# -----------------------------
# Footer
# -----------------------------
render_footer()
