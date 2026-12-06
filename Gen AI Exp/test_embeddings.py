from src.embeddings import get_embedding_model

# Initialize Google embedding model
embeddings = get_embedding_model()

documents = [
    "HPC job requesting 4 nodes, 64 GB memory and 16 processors.",
    "Python workload requesting 2 nodes and 32 GB memory."
]

# Generate document embeddings
vectors = embeddings.embed_documents(documents)

# Generate query embedding
query = "HPC job requiring multiple nodes and high memory"

query_vector = embeddings.embed_query(query)

print("\nGoogle Embedding Integration Successful!")

print("Number of documents:", len(vectors))
print("Document dimensions:", len(vectors[0]))
print("Query dimensions:", len(query_vector))
print("First 10 values:", vectors[0][:10])