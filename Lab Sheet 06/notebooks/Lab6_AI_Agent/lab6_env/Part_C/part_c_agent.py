import streamlit as st
import pymupdf
import hashlib

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

from rag_pipeline import ask_question


# 1. Page configuration
st.set_page_config(
    page_title="University PDF Assistant",
    page_icon="📚",
    layout="wide"
)

# 2. Application title
st.title("📚 University PDF Assistant")
st.write(
    "Upload your PDF documents and ask questions "
    "based on their content."
)

# 3. Connect to the existing ChromaDB
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

vector_store = Chroma(
    collection_name="university_docs",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# 4. Initialize session state
if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

if "messages" not in st.session_state:
    st.session_state.messages = []

# 5. PDF upload section
st.header("Upload PDF Documents")

uploaded_files = st.file_uploader(
    "Choose one or more PDF files",
    type=["pdf"],
    accept_multiple_files=True
)

# 6. Process uploaded PDFs
if st.button("Process Uploaded PDFs"):

    if not uploaded_files:
        st.warning("Please upload at least one PDF file.")

    else:
        new_documents = []

        with st.spinner("Reading and processing PDFs..."):

            for uploaded_file in uploaded_files:

                file_bytes = uploaded_file.getvalue()
                file_hash = hashlib.sha256(file_bytes).hexdigest()

                if file_hash in st.session_state.processed_files:
                    continue

                pdf = pymupdf.open(
                    stream=file_bytes,
                    filetype="pdf"
                )

                for page_number, page in enumerate(pdf):

                    text = page.get_text()

                    if text.strip():
                        new_documents.append(
                            Document(
                                page_content=text,
                                metadata={
                                    "source": uploaded_file.name,
                                    "page": page_number + 1
                                }
                            )
                        )

                pdf.close()

                st.session_state.processed_files.add(file_hash)

        if new_documents:

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = text_splitter.split_documents(
                new_documents
            )

            with st.spinner("Storing documents in ChromaDB..."):

                vector_store.add_documents(chunks)

            st.success(
                f"Successfully processed {len(uploaded_files)} "
                f"selected PDF file(s). Created {len(chunks)} "
                "text chunks."
            )

        else:
            st.info(
                "No new PDF documents to process. "
                "These files have already been processed "
                "in this session."
            )

# 7. Chat section
st.divider()

st.header("💬 Ask Questions")

# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Question input
question = st.chat_input(
    "Ask a question about your uploaded documents..."
)

if question:

    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Finding information and generating answer..."):

            try:
                answer = ask_question(question)
                st.markdown(answer)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as e:
                st.error(f"An error occurred: {e}")
