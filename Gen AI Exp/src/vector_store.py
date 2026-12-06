
from pathlib import Path
from langchain_chroma import Chroma

from src.embeddings import get_embedding_model
from src.document_loader import load_hpc_documents

# Persistent database location
VECTORSTORE_PATH = Path("vectorstore/chroma_db")

COLLECTION_NAME = "hpmo_jobs"


def create_vector_store():
    # Load embedding model
    embeddings = get_embedding_model()

    # Load HPC reference documents
    documents = load_hpc_documents()

    # Create persistent ChromaDB collection
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTORSTORE_PATH)
    )

    print("ChromaDB vector store created successfully!")
    print("Documents indexed:", vector_store._collection.count())
    print("Database location:", VECTORSTORE_PATH)

    return vector_store


if __name__ == "__main__":
    create_vector_store()
