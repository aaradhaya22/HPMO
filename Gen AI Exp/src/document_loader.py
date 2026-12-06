
import pandas as pd
from langchain_core.documents import Document
from pathlib import Path

# Path to the reference dataset
DATA_PATH = Path("data/processed/hpmo_rag_reference.csv")


def load_hpc_documents():
    df = pd.read_csv(DATA_PATH)

    documents = []

    for _, row in df.iterrows():

        # Features used for similarity search
        page_content = f"""
        HPC Job ID: {row['job_id']}
        Python Job: {row['python_job']}
        Reframe Job: {row['reframe_job']}
        Partition: {row['partition']}
        Nodes Requested: {row['nodes_req']}
        Processors Requested: {row['processors_req']}
        Memory Requested: {row['memory_req_gb']} GB
        Wallclock Requested: {row['wallclock_req']}
        GPUs Requested: {row['gpus_requested']}
        QoS: {row['qos']}
        Day of Week: {row['day_of_week']}
        Hour: {row['hour']}
        Dataset Source: {row['dataset_source']}
        """

        # Outcomes are metadata, not part of embedding text
        metadata = {
            "job_id": str(row["job_id"]),
            "estimated_peak_gb": float(row["estimated_peak_gb"]),
            "state": str(row["state"]),
            "state_simple": str(row["state_simple"]),
            "data_quality_status": str(row["data_quality_status"])
        }

        documents.append(
            Document(
                page_content=page_content.strip(),
                metadata=metadata
            )
        )

    return documents
