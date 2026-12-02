from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

# 1. Load the embedding model
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:0.6b"
)

# 2. Connect to the existing ChromaDB
vector_store = Chroma(
    collection_name="university_docs",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# 3. Create a retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 4}
)

# 4. Load the LLM
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# 5. Create the prompt template
prompt = ChatPromptTemplate.from_template("""
Answer the question using only the information
provided in the context below.

If the answer is not available in the context,
say that you cannot find the answer in the uploaded documents.

Context:
{context}

Question:
{question}

Answer:
""")

# 6. Create the question-answering function
def ask_question(question):

    # Retrieve relevant documents
    documents = retriever.invoke(question)

    # Combine retrieved text
    context = "\n\n".join(
        [doc.page_content for doc in documents]
    )

    # Generate an answer
    response = llm.invoke(
        prompt.format(
            context=context,
            question=question
        )
    )

    return response.content


# 7. Test the RAG pipeline
if __name__ == "__main__":

    question = input("Enter your question: ")

    answer = ask_question(question)

    print("\nAnswer:")
    print(answer)
