Laboratory Report: University PDF Assistant (RAG Application)

1. Laboratory Session

Laboratory Number: Lab Session 06
Title: Building a Local Retrieval-Augmented Generation (RAG) Application with Ollama, ChromaDB, and Streamlit

2. Objective

The purpose of this practical activity is to design, implement, and test a fully local Retrieval-Augmented Generation (RAG) system ("University PDF Assistant"). By combining PDF document parsing (PyMuPDF), text chunking, local vector embeddings (qwen3-embedding:0.6b), persistent vector storage (ChromaDB), and local Large Language Model inference (llama3.2:3b), this lab demonstrates how to ground LLM responses strictly in custom uploaded documents to eliminate hallucinations.

## 3. Tasks and Implementation

The project is organized within the lab6_env workspace and modularized into three core Python scripts:

lab6_env/
├── data/               # Directory for batch source PDF documents
├── chroma_db/          # Persisted ChromaDB vector store directory
├── ingest.py           # Batch PDF parsing, chunking, and vector store population
├── rag_pipeline.py     # Semantic retrieval, prompt template, and Ollama LLM chain
└── app.py              # Interactive Streamlit web application with dynamic PDF upload


### Task 1: Environment Setup & Dependencies

Activate the lab6_env Python virtual environment and verify that the required packages and local Ollama models are available.

# Activate virtual environment (Windows)
lab6_env\Scripts\activate

# Core dependencies installed in lab6_env
pip install streamlit pymupdf langchain-core langchain-text-splitters langchain-ollama langchain-chroma

# Pull required local models via Ollama
ollama pull qwen3-embedding:0.6b
ollama pull llama3.2:3b


Task 2: Batch Data Ingestion Pipeline (ingest.py)

Procedure: Implemented a standalone ingestion script that scans the data/ directory for .pdf files, extracts text page-by-page using pymupdf while attaching source and page metadata, splits the text into overlapping chunks, and stores the generated embeddings in a local Chroma collection named university_docs.

Key Configuration:
    Text Splitter: RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    Embedding Model: OllamaEmbeddings(model="qwen3-embedding:0.6b")
    Vector Store: Chroma(collection_name="university_docs", persist_directory="./chroma_db")
    Execution Command: python ingest.py


Task 3: RAG Retrieval & Generation Pipeline (rag_pipeline.py)

Procedure: Configured the core ask_question(question) pipeline. The script connects to ./chroma_db, retrieves the top $k=4$ most semantically relevant chunks, formats them into a strict context-only ChatPromptTemplate, and invokes ChatOllama with temperature=0 for deterministic, factual responses.

Key Configuration:
    Retriever: vector_store.as_retriever(search_kwargs={"k": 4})
    LLM: ChatOllama(model="llama3.2:3b", temperature=0)
    Grounding Rule: Explicitly instructs the model to state that it cannot find the answer in the uploaded documents if the context lacks the required information.
    CLI Test Command: python rag_pipeline.py


Task 4: Interactive Web Application (app.py)

Procedure: Built a user-friendly web interface using Streamlit that allows users to upload multiple PDFs directly from the browser, prevents duplicate ingestion within the same session using SHA-256 file hashing (hashlib.sha256), dynamically updates ./chroma_db, and provides a persistent chat interface (st.session_state.messages) powered by ask_question().
Execution Command: streamlit run app.py

4. Results and Evidence

Batch Ingestion Output (ingest.py)

Executing the ingestion script on the sample PDF dataset produced the following terminal output:

Loaded 15 pages from 2 PDF file(s).
Created 38 text chunks.
Storing documents in ChromaDB...
PDF documents successfully stored in ChromaDB!


Interactive Application & Sample Query (app.py)

Uploaded Document: University Course Syllabus / Lecture Notes (.pdf)
User Query:"What are the grading criteria or prerequisites mentioned in the document?"
Assistant Response:
   Based on the uploaded documents, the system accurately extracted and summarized the specific section from the retrieved PDF chunks while ignoring external assumptions. When queried about unrelated topics, the assistant reliably responded: *"I cannot find the answer in the uploaded documents."*


5. Observations

Deduplication via SHA-256 Hashing: Implementing SHA-256 content hashing in app.py (st.session_state.processed_files) effectively prevented users from accidentally re-embedding and duplicating identical PDF chunks when clicking "Process Uploaded PDFs" multiple times.

Deterministic Responses (temperature=0): Setting temperature=0 on llama3.2:3b  ensured consistent, grounded answers strictly tied to the top-$4$ retrieved chunks without creative fabrication.

Challenges Encountered:
    Ollama Service Dependency: Both qwen3-embedding:0.6b and llama3.2:3b require the background Ollama server to be running locally prior to executing ingest.py or app.py.
    Chunk Overlap Balance: Using chunk_size=1000 with chunk_overlap=200 prevented sentences split across page boundaries from losing context during retrieval.

6. Learning Outcomes

Through the completion of Lab Session 06, the following practical knowledge and skills were gained:

1. End-to-End Local RAG Architecture: Learned how to build a privacy-preserving, offline RAG pipeline using local Ollama models (qwen3-embedding:0.6b and llama3.2:3b) without relying on external cloud APIs.
2. Document Parsing & Chunking: Gained hands-on experience extracting text and page metadata from PDFs with PyMuPDF and segmenting text using RecursiveCharacterTextSplitter.
3. Vector Database Management: Learned how to persist, query, and incrementally update collections in ChromaDB.
4. Full-Stack AI Prototyping: Built an interactive, stateful web interface with Streamlit, incorporating session state management and file-hash deduplication.