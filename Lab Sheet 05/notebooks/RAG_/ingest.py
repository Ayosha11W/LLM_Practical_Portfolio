
from pathlib import Path
import pymupdf

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


#1. Find all PDF files in the data folder
data_folder = Path("data")
pdf_files = list(data_folder.glob("*.pdf"))

if not pdf_files:
    print("No PDF files found in the data folder.")
    exit()

#2. Read the PDF files
documents = []

for pdf_file in pdf_files:
    pdf = pymupdf.open(pdf_file)

    for page_number, page in enumerate(pdf):
        text = page.get_text()

        if text.strip():
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": pdf_file.name,
                        "page": page_number + 1
                    }
                )
            )

    pdf.close()

print(f"Loaded {len(documents)} pages from {len(pdf_files)} PDF file(s).")

#3. Split the text into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print(f"Created {len(chunks)} text chunks.")

#4. Convert text into embeddings
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

#5. Store the embeddings in ChromaDB
vector_store = Chroma(
    collection_name="university_docs",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

try:
    print("Storing documents in ChromaDB...")

    vector_store.add_documents(chunks)

    print("PDF documents successfully stored in ChromaDB!")

except Exception as e:
    print("Error while storing documents:")
    print(e)
