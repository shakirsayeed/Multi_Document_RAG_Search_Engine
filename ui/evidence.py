import streamlit as st
from typing import List

from core.schemas import AnswerSource, SourceType


def render_evidence(answer: str, sources: List[AnswerSource]):
    tab_answer, tab_docs, tab_web = st.tabs(
        ["💬 Answer", "📄 Document Evidence", "🌐 Web Evidence"]
    )

    with tab_answer:
        st.markdown(answer)

    with tab_docs:
        doc_sources = [s for s in sources if s.source_type != SourceType.WEB]
        if not doc_sources:
            st.info("No document evidence used.")
        for src in doc_sources:
            st.markdown(f"**{src.title}**")
            st.markdown(src.reference)
            st.caption(src.snippet)

    with tab_web:
        web_sources = [s for s in sources if s.source_type == SourceType.WEB]
        if not web_sources:
            st.info("No web evidence used.")
        for src in web_sources:
            st.markdown(f"**{src.title}**")
            st.markdown(src.reference)
            st.caption(src.snippet)
