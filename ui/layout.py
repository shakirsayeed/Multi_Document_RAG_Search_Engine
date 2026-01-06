import streamlit as st


def render_header():
    st.markdown(
        """
        <h2 style="text-align:center;">
        🔎 Hybrid Multi-Document RAG Search Engine
        </h2>
        <p style="text-align:center; color:gray;">
        Document Search + Real-Time Web Search with Citations
        </p>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:gray;'>"
        "Built with LangChain • FAISS • Tavily • Groq • Streamlit"
        "</p>",
        unsafe_allow_html=True,
    )
