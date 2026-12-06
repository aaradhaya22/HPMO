
from langchain_chroma import Chroma

from src.embeddings import get_embedding_model
from src.vector_store import VECTORSTORE_PATH, COLLECTION_NAME


def get_vector_store():
    embeddings = get_embedding_model()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTORSTORE_PATH)
    )

    return vector_store


def get_retriever():
    vector_store = get_vector_store()

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    return retriever


def retrieve_similar_jobs(query):
    retriever = get_retriever()
    return retriever.invoke(query)


def retrieve_with_scores(query, k=5):
    vector_store = get_vector_store()

    results = vector_store.similarity_search_with_score(
        query,
        k=k
    )

    for i, (doc, score) in enumerate(results, start=1):
        print(f"\n--- Result {i} ---")
        print("Job ID:", doc.metadata["job_id"])
        print("Distance:", round(score, 4))
        print(
            "Memory Requested:",
            doc.page_content.split("Memory Requested:")[1].split("\n")[0].strip()
        )
        print("Estimated Peak:", doc.metadata["estimated_peak_gb"], "GB")
        print("Status:", doc.metadata["state"])

    return results


if __name__ == "__main__":

    query = """
    HPC job requiring 1 node, 36 processors,
    83.25 GB memory and no GPU resources.
    """

    print("Query:", query)
    print("\nRetrieval Results:")

    retrieve_with_scores(query, k=5)
