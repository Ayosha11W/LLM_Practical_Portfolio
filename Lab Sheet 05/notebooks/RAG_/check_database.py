
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

vector_store = Chroma(
    collection_name="university_docs",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

print("Total document chunks:", vector_store._collection.count())

question = "What is PUSL 3205 Large Language Models and Generative AI?"

results = vector_store.similarity_search_with_score(
    question,
    k=5
)

print("\nDetailed Retrieved Documents:")

for i, (doc, score) in enumerate(results, 1):
    print(f"\nDocument {i}")
    print("Similarity distance:", score)
    print("Metadata:", doc.metadata)
    print("Content length:", len(doc.page_content))
    print("Full content:")
    print(doc.page_content)
    print("-" * 60)
