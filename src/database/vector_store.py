from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

vector_store = Chroma(
    collection_name="documents_collection",
    embedding_function=embeddings,
    persist_directory="./vector_chroma_db",
)
