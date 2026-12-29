"""
Corpus for the SmileyFaceSupport multi-agent system.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import load_dataset
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    SparseVector,
    PointStruct,
    Record,
    QueryRequest,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
    ScoredPoint
)

from transformers import AutoTokenizer
import fastembed
from fastembed import SparseEmbedding, SparseTextEmbedding, TextEmbedding
from dotenv import load_dotenv
from src.config import get_logger
from src.resilience import retry_call

logger = get_logger("corpus")

print(f"Fast embed version: {fastembed.__version__}")

# -------------------------------------------------------------
#  Load dataset 
# -------------------------------------------------------------
IT_DATASET_NAME = "w1z4rd3k/it-support-l1-ticket-classification"
IT_COLLECTION_NAME = "itsupporttickets"
HR_COLLECTION_NAME = "hrpolicies"
HR_DATASET_FILENAME = "hr_policy.json"
QDRANT_CLIENT = QdrantClient(":memory:")
RRF_K_FACTOR = 60

# -------------------------------------------------------------
# Preprocess the data
# -------------------------------------------------------------
#def load_preprocess_it_dataset(limit: int = 10):
#    it_dataset = load_dataset(IT_DATASET_NAME, split="train")
#    df = pd.DataFrame(it_dataset)
#    df = df.drop_duplicates(subset=["user_message"])
#    df = df[df["language"] == "en"]
#    #remove empty strings
#    df = df[df["user_message"].str.len() > 0]
#    return df.head(limit)

##Remove- Temporrary fix to limit the dataset to 10 rows
def load_preprocess_it_dataset():
    it_dataset = load_dataset(IT_DATASET_NAME, split="train")
    df = pd.DataFrame(it_dataset)
    df = df.drop_duplicates(subset=["user_message"])
    df = df[df["language"] == "en"]
    #remove empty strings
    df = df[df["user_message"].str.len() > 0]
    return df

# -------------------------------------------------------------
# Construct the documents that will be used for the RAG pipeline
# -------------------------------------------------------------
def build_document(row):
    parts = []
    parts.append(f"user_message: {row['user_message']}")
    parts.append(f"id: {row['id']}")
    parts.append(f"category: {row['category']}")
    parts.append(f"subcategory: {row["subcategory"]}")
    parts.append(f"product: {row["product"]}")
    parts.append(f"environment: {row["environment"]}")
    parts.append(f"resolution_steps: {row["resolution_steps"]}")
    parts.append(f"tags: {row["tags"]}")

    return "\n\n".join(parts).strip()

# -------------------------------------------------------------
# Load Sparse Model
# -------------------------------------------------------------
def load_sparse_model():
    sparse_model = SparseTextEmbedding(
        model_name="prithivida/Splade_PP_en_v1",
        batch_size=32
    )
    return sparse_model

# -------------------------------------------------------------
# Load Dense Model
# -------------------------------------------------------------
def load_dense_model():
    dense_model = TextEmbedding(
        model_name="BAAI/bge-large-en-v1.5",
        batch_size=32
    )
    return dense_model

# -------------------------------------------------------------
# Generate Sparse Embeddings
# -------------------------------------------------------------
def generate_sparse_embeddings(text_list):
    sparse_model = load_sparse_model()
    sparse_embeddings = list(sparse_model.embed(text_list))
    return sparse_embeddings

# -------------------------------------------------------------
# Generate Dense Embeddings
# -------------------------------------------------------------
def generate_dense_embeddings(text_list):
    dense_model = load_dense_model()
    dense_embeddings = list(dense_model.embed(text_list))
    return dense_embeddings


# -------------------------------------------------------------
# Build Corpus
# -------------------------------------------------------------
def build_corpus(df):
    df["combined_text"] = df.apply(build_document, axis=1)
    text_list = df["combined_text"].tolist()
    df["sparse_embeddings"] = generate_sparse_embeddings(text_list)
    df["dense_embeddings"] = generate_dense_embeddings(text_list)
    return df


# -------------------------------------------------------------
# Create Qdrant Collection
# -------------------------------------------------------------
def create_qdrant_collection(df, collection_name=IT_COLLECTION_NAME):
    client = QDRANT_CLIENT if QDRANT_CLIENT is not None else QdrantClient(":memory:")
    # Named vectors match the keys written by make_points and read by search_qdrant.
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "text-dense": VectorParams(size=1024, distance=Distance.COSINE),
        },
        sparse_vectors_config={
            "text-sparse": SparseVectorParams(
                index=SparseIndexParams(on_disk=False),
            ),
        },
    )
    return client

# -------------------------------------------------------------
# Make Points
# -------------------------------------------------------------
def make_points(df: pd.DataFrame) -> list[PointStruct]:
    """Convert DataFrame rows into Qdrant PointStruct objects."""
    sparse_vectors = df["sparse_embeddings"].tolist()
    doc_texts = df["combined_text"].tolist()
    dense_vectors = df["dense_embeddings"].tolist()
    rows = df.to_dict(orient="records")

    points = []
    for idx, (text, sparse_vector, dense_vector) in enumerate(
        zip(doc_texts, sparse_vectors, dense_vectors)
    ):
        sparse_vector = SparseVector(
            indices=sparse_vector.indices.tolist(),
            values=sparse_vector.values.tolist()
        )

        point = PointStruct(
            id=idx,
            payload={
                "text": text,
                "id": rows[idx]["id"],
                "category": rows[idx]["category"],
                "subcategory": rows[idx]["subcategory"],
                "product": rows[idx]["product"],
                "environment": rows[idx]["environment"],
                "resolution_steps": rows[idx]["resolution_steps"],
                "tags": rows[idx]["tags"]
            },
            vector={
                "text-sparse": sparse_vector,
                "text-dense": dense_vector.tolist(),
            },
        )
        points.append(point)
    return points

# -------------------------------------------------------------
# Upload to Qdrant
# -------------------------------------------------------------
def upload_to_qdrant(df, client, collection_name=IT_COLLECTION_NAME):
    points = make_points(df)
    client.upsert(collection_name, points)
    return client

# -------------------------------------------------------------
# Search Qdrant
# -------------------------------------------------------------
def search_qdrant(query_text: str, 
    top_k: int = 3, 
    client: QdrantClient = None, 
    collection_name: str = None,
    use_sparse: bool = True,
    use_dense: bool = True
) -> list[list[ScoredPoint]]:
    """
    Perform hybrid search: run dense AND sparse search in parallel,
    return both result lists.
    """
    logger.info(f"Searching Qdrant for query: {query_text}, top_k: {top_k}, use_sparse: {use_sparse}, use_dense: {use_dense}, collection_name: {collection_name} ")
    try:
        query_sparse_vectors = retry_call(
            lambda: generate_sparse_embeddings([query_text]),
            label="sparse embedding",
        )
        query_dense_vector = retry_call(
            lambda: generate_dense_embeddings([query_text]),
            label="dense embedding",
        )
    except Exception as e:
        logger.error(f"Error generating sparse and dense embeddings: {e}")
        raise RuntimeError("Knowledge base embedding failed") from e

    try:
        search_results = retry_call(
            lambda: client.query_batch_points(
                collection_name=collection_name,
                requests=[
                    QueryRequest(
                        query=query_dense_vector[0].tolist(),
                        using="text-dense",
                        limit=top_k,
                        with_payload=True,
                    ),
                    QueryRequest(
                        query=SparseVector(
                            indices=query_sparse_vectors[0].indices.tolist(),
                            values=query_sparse_vectors[0].values.tolist(),
                        ),
                        using="text-sparse",
                        limit=top_k,
                        with_payload=True,
                    ),
                ],
            ),
            label="Qdrant search",
        )
    except Exception as e:
        logger.error(f"Error searching Qdrant: {e}")
        raise RuntimeError("Knowledge base search failed") from e

    return [search_results[0].points, search_results[1].points]


# -------------------------------------------------------------
# Ranked List of Search Results 
# -------------------------------------------------------------
def rank_list(search_result: list[ScoredPoint]):
    """Convert Qdrant search results to (id, rank) pairs."""
    return [(point.id, rank + 1) for rank, point in enumerate(search_result)]


# -------------------------------------------------------------
# Reciprocal Rank Fusion
# ------------------------------------------------------------- 
def rrf(rank_lists, k=60, default_rank=1000) -> list[tuple]:
    """Fuse ranked lists. Each result is (item_id, fused_score), highest score first."""
    all_items = set(item for rank_list in rank_lists for item, _ in rank_list)
    item_to_index = {item: idx for idx, item in enumerate(all_items)}

    rank_matrix = np.full((len(all_items), len(rank_lists)), default_rank)

    for list_idx, rank_list in enumerate(rank_lists):
        for item, rank in rank_list:
            rank_matrix[item_to_index[item], list_idx] = rank

    rrf_scores = np.sum(1.0 / (k + rank_matrix), axis=1)

    sorted_indices = np.argsort(-rrf_scores)
    index_to_item = {idx: item for item, idx in item_to_index.items()}
    return [
        (index_to_item[idx], float(rrf_scores[idx]))
        for idx in sorted_indices
    ]

# -------------------------------------------------------------
# Embed IT KB and upload to Qdrant
# -------------------------------------------------------------
@lru_cache(maxsize=1)
def embed_upload_it_knowledge_base(collection_name: str = IT_COLLECTION_NAME) -> QdrantClient:
    """Index the knowledge base once and return that same client on later calls."""
    logger.info("Embedding knowledge base into collection %s", collection_name)
    df = build_corpus(load_preprocess_it_dataset())
    client = create_qdrant_collection(df, collection_name=collection_name)
    return upload_to_qdrant(df, client, collection_name=collection_name)


# -------------------------------------------------------------
# Retrieve using RRF and return top k
# -------------------------------------------------------------
def retrieve_using_rrf_and_return_top_k(
    query: str,
    client: QdrantClient = QDRANT_CLIENT,
    collection_name: str = IT_COLLECTION_NAME,
    top_k: int = 60,
) -> list[Record]:
    """Fuse dense and sparse hits, then return the top_k records in RRF order.

    Each record's payload includes fused_score from rrf.
    """
    search_results = search_qdrant(
        query, top_k=top_k, client=client, collection_name=collection_name
    )
    rank_lists = [rank_list(result) for result in search_results]
    # this is a list of tuples (item_id, score)
    rrf_rank_list = rrf(rank_lists, RRF_K_FACTOR)[:top_k]
    if not rrf_rank_list:
        return []

    fused_records = client.retrieve(
        collection_name=collection_name,
        ids=[item_id for item_id, _score in rrf_rank_list],
    )
    records_by_id = {record.id: record for record in fused_records}
    scored_records = []
    for item_id, fused_score in rrf_rank_list:
        record = records_by_id.get(item_id)
        if record is None:
            continue
        payload = dict(record.payload or {})
        payload["fused_score"] = fused_score
        record.payload = payload
        scored_records.append(record)
    return scored_records


# -------------------------------------------------------------
# Load the HR policy file
# -------------------------------------------------------------
def load_hr_dataset(filename: str = HR_DATASET_FILENAME) -> list[dict]:
    """Load Category and Policy records from the HR policy JSON file."""
    path = Path(filename)
    if not path.is_file():
        path = Path(__file__).resolve().parent.parent / filename
    with path.open(encoding="utf-8") as policy_file:
        policies = json.load(policy_file)

    records = []
    for policy in policies:
        category = str(policy.get("Category") or "").strip()
        text = str(policy.get("Policy") or "").strip()
        if category and text:
            records.append({"Category": category, "Policy": text})
    return records


# -------------------------------------------------------------
# Chunk HR policies
# -------------------------------------------------------------
def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[str]:
    """Split text on whitespace into overlapping chunks."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            split_at = text.rfind(" ", start, end)
            if split_at > start:
                end = split_at
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks


def build_hr_document(category: str, policy: str) -> str:
    return f"category: {category}\n\npolicy: {policy}".strip()


def chunk_hr_dataset(
    policies: list[dict],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[dict]:
    """Turn each policy into one or more documents for embedding."""
    chunks = []
    for policy in policies:
        for chunk_index, policy_chunk in enumerate(
            chunk_text(policy["Policy"], chunk_size, chunk_overlap)
        ):
            chunks.append({
                "category": policy["Category"],
                "policy": policy_chunk,
                "chunk_index": chunk_index,
                "combined_text": build_hr_document(policy["Category"], policy_chunk),
            })
    return chunks


# -------------------------------------------------------------
# Build HR Corpus
# -------------------------------------------------------------
def build_hr_corpus(chunks: list[dict]) -> list[dict]:
    text_list = [chunk["combined_text"] for chunk in chunks]
    sparse_embeddings = generate_sparse_embeddings(text_list)
    dense_embeddings = generate_dense_embeddings(text_list)
    for chunk, sparse_embedding, dense_embedding in zip(
        chunks, sparse_embeddings, dense_embeddings
    ):
        chunk["sparse_embeddings"] = sparse_embedding
        chunk["dense_embeddings"] = dense_embedding
    return chunks


# -------------------------------------------------------------
# Make HR Points
# -------------------------------------------------------------
def make_hr_points(chunks: list[dict]) -> list[PointStruct]:
    """Convert chunked HR records into Qdrant points with the same vector names as IT."""
    points = []
    for idx, chunk in enumerate(chunks):
        sparse_vector = chunk["sparse_embeddings"]
        point = PointStruct(
            id=idx,
            payload={
                "text": chunk["combined_text"],
                "category": chunk["category"],
                "policy": chunk["policy"],
                "chunk_index": chunk["chunk_index"],
            },
            vector={
                "text-sparse": SparseVector(
                    indices=sparse_vector.indices.tolist(),
                    values=sparse_vector.values.tolist(),
                ),
                "text-dense": chunk["dense_embeddings"].tolist(),
            },
        )
        points.append(point)
    return points


# -------------------------------------------------------------
# Upload HR policies to Qdrant
# -------------------------------------------------------------
def upload_hr_kb_to_qdrant(chunks, client, collection_name=HR_COLLECTION_NAME):
    points = make_hr_points(chunks)
    client.upsert(collection_name, points)
    return client


# -------------------------------------------------------------
# Embed HR KB and upload to Qdrant
# -------------------------------------------------------------
@lru_cache(maxsize=1)
def embed_upload_hr_knowledge_base(collection_name: str = HR_COLLECTION_NAME) -> QdrantClient:
    """Chunk and index the HR policies once; later calls return the same client."""
    logger.info("Embedding HR knowledge base into collection %s", collection_name)
    chunks = build_hr_corpus(chunk_hr_dataset(load_hr_dataset()))
    client = create_qdrant_collection(chunks, collection_name=collection_name)
    return upload_hr_kb_to_qdrant(chunks, client, collection_name=collection_name)


# -------------------------------------------------------------
# Retrieve HR policies using RRF and return top k
# -------------------------------------------------------------
def retrieve_hr_using_rrf_and_return_top_k(
    query: str,
    client: QdrantClient = QDRANT_CLIENT,
    collection_name: str = HR_COLLECTION_NAME,
    top_k: int = 60,
) -> list[Record]:
    """Search the HR collection with the same dense/sparse fusion as the IT collection."""
    return retrieve_using_rrf_and_return_top_k(
        query, client, collection_name, top_k
    )



