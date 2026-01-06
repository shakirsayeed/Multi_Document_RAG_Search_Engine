import streamlit as st
from pathlib import Path


UPLOAD_DIR = Path("input_data")
UPLOAD_DIR.mkdir(exist_ok=True)


def render_sidebar(index_loaded: bool):
    st.sidebar.header("⚙️ Controls")

    # -----------------------------
    # Web Search Toggle
    # -----------------------------
    use_web = st.sidebar.toggle(
        "Enable Real-Time Web Search",
        value=True,
        help="Uses Tavily to fetch live information",
    )

    st.sidebar.markdown("---")

    # -----------------------------
    # Document Upload Section
    # -----------------------------
    st.sidebar.subheader("📤 Upload Documents")

    uploaded_file = st.sidebar.file_uploader(
        "Upload PDF / TXT / MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=False,
    )

    if uploaded_file:
        file_path = UPLOAD_DIR / uploaded_file.name

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        st.sidebar.success("✅ Document uploaded successfully")

    else:
        st.sidebar.info("⬆️ Upload document first")

    # -----------------------------
    # Show Uploaded Documents
    # -----------------------------
    st.sidebar.markdown("---")
    st.sidebar.subheader("📄 Uploaded Files")

    uploaded_files = list(UPLOAD_DIR.glob("*"))

    if uploaded_files:
        for file in uploaded_files:
            st.sidebar.write(f"• {file.name}")
    else:
        st.sidebar.caption("No documents uploaded yet.")

    # -----------------------------
    # FAISS Index Status
    # -----------------------------
    st.sidebar.markdown("---")
    st.sidebar.subheader("🧠 Vector Index Status")

    if index_loaded:
        st.sidebar.success("FAISS index loaded")
    else:
        st.sidebar.warning("FAISS index not found")

    return use_web
