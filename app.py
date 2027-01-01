"""Run with: streamlit run app.py"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from assistant import answer, language_model
from library import Library, UnreadableDocument, local_embeddings

load_dotenv()
SAMPLE = Path(__file__).parent / "sample" / "logistics-handbook.pdf"
st.set_page_config(page_title="Logistics document search", page_icon="📦")


@st.cache_resource(show_spinner="Loading the search model")
def open_library() -> Library:
    return Library(Path(os.getenv("LIBRARY_DIR", "chroma_db")), local_embeddings())


library = open_library()
st.title("Logistics document search")
st.write("Ask about your PDFs. Answers come only from the documents, with the page they came from.")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Add to library", disabled=not uploads):
        for upload in uploads:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "upload.pdf"
                path.write_bytes(upload.getbuffer())
                try:
                    st.success(f"{upload.name}: {library.add(path, upload.name)} passages added")
                except UnreadableDocument as error:
                    st.error(str(error))
    names = library.names()
    if not names and st.button("Use the sample handbook"):
        library.add(SAMPLE)
        st.rerun()
    for name in names:
        st.write(f"- {name}")
    if names:
        chosen = st.selectbox("Remove a document", names, index=None)
        if st.button("Remove", disabled=chosen is None):
            library.remove(chosen)
            st.rerun()

history = st.session_state.setdefault("history", [])


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        if message.get("passages"):
            with st.expander("Passages used"):
                for i, p in enumerate(message["passages"], 1):
                    st.markdown(f"**[{i}] {p.source}, page {p.page}**")
                    st.text(p.text)


for message in history:
    show(message)

if not os.getenv("GROQ_API_KEY"):
    st.warning("Add GROQ_API_KEY to the .env file to get answers. See the README.")
elif question := st.chat_input("How long can goods stay in storage?", disabled=not names):
    history.append({"role": "user", "text": question})
    show(history[-1])
    with st.spinner("Searching the documents"):
        try:
            text, passages = answer(question, library, language_model())
        except Exception:
            text, passages = "The language model didn't answer. Check your key and connection, then try again.", []
    history.append({"role": "assistant", "text": text, "passages": passages})
    show(history[-1])
