import json
from operator import index
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from FlagEmbedding import BGEM3FlagModel

BASE_DIR = Path(__file__).resolve().parent

CHUNKS_FILE = BASE_DIR / "all_chunks_with_summaries.json"
DB_PATH = str(BASE_DIR / "ain_chroma_db")

COLLECTION_NAME = "ain_chunks"

def load_chunks():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print(f"Loaded {len(chunks)} chunks.")

    return chunks

def get_chroma_collection():
    client = chromadb.PersistentClient(path=DB_PATH)

    collection = client.get_collection(name=COLLECTION_NAME)

    print("Connected to Chroma database.")

    return collection

def load_embedding_model():
    model = BGEM3FlagModel(
        "BAAI/bge-m3",
        use_fp16=False
    )

    print("BGE-M3 model loaded successfully.")

    return model

def build_bm25_index(chunks):
    documents = []

    for chunk in chunks:
        title = chunk.get("title") or ""
        content = chunk.get("content") or ""

        text = f"{title}\n{content}".strip()

        documents.append(text)

    tokenized_corpus = [doc.split() for doc in documents]

    bm25 = BM25Okapi(tokenized_corpus)

    print("BM25 index created successfully.")

    return bm25, documents

def search_dense(model, collection, question, top_k=5):
    query_embedding = model.encode(
        [question],
        max_length=2048,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False
    )["dense_vecs"][0].tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    return results

def search_bm25(bm25, question, top_k=5):
    tokenized_query = question.split()

    scores = bm25.get_scores(tokenized_query)

    # Keep only documents with an actual keyword match
    top_indices = [
        index
        for index in scores.argsort()[::-1]
        if scores[index] > 0
    ][:top_k]

    return top_indices, scores

def display_dense_results(results):
    print("\n========== DENSE RETRIEVAL ==========")

    for rank in range(len(results["ids"][0])):
        chunk_id = results["ids"][0][rank]
        metadata = results["metadatas"][0][rank]
        distance = results["distances"][0][rank]

        similarity = 1 - distance

        print(f"\nRank: {rank + 1}")
        print(f"Chunk ID: {chunk_id}")
        print(f"Title: {metadata.get('title', 'N/A')}")
        print(f"Similarity: {similarity:.4f}")

def display_bm25_results(top_indices, scores, chunks):
    print("\n========== BM25 RETRIEVAL ==========")

    for rank, index in enumerate(top_indices, start=1):
        chunk = chunks[index]

        print(f"\nRank: {rank}")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Title: {chunk.get('title', 'N/A')}")
        print(f"BM25 Score: {scores[index]:.4f}")


def main():
    chunks = load_chunks()

    collection = get_chroma_collection()

    model = load_embedding_model()

    bm25, documents = build_bm25_index(chunks)

    question = input("\nEnter your question: ")

    evidence = get_agent_evidence(
    question, model, collection, bm25, chunks
)
    print("\n========== ONE EVIDENCE ITEM ==========")
    print(evidence[0])
    for item in evidence:
        if item["clause_number"] == "१६०":
            print("\n========== SECTION 160 EVIDENCE ==========")
            print(item)
            break
    print("\n========== STRUCTURED AGENT EVIDENCE ==========")
    print("Total evidence chunks:", len(evidence))

    for item in evidence:
        print(item["chunk_id"], "-", item["title"])

    # display_rrf_results(ranked_results, chunks)



def retrieve_hybrid(question, model, collection, bm25, chunks, bm25_question=None):

    dense_results = search_dense(
        model, collection, question, top_k=5
    )

    display_dense_results(dense_results)

    bm25_query = bm25_question if bm25_question else question

    bm25_indices, bm25_scores = search_bm25(
        bm25, bm25_query, top_k=10
    )

    display_bm25_results(
        bm25_indices, bm25_scores, chunks
    )

    ranked_results = reciprocal_rank_fusion(
        dense_results, bm25_indices, chunks, k=60
    )

    display_rrf_results(ranked_results, chunks)

    return ranked_results


def prepare_agent_evidence(ranked_results, chunks):

    chunks_by_id = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    evidence = []

    for chunk_id, score in ranked_results:

        chunk = chunks_by_id[chunk_id]

        evidence_item = {
        "chunk_id": chunk_id,
        "clause_number": chunk.get("clause_number"),
        "title": chunk.get("title"),
        "content": chunk.get("content"),
        "referenced_annexes": chunk.get("referenced_annexes", []),
        "rrf_score": score
}

        evidence.append(evidence_item)

    return evidence

def get_agent_evidence(
    question, model, collection, bm25, chunks, bm25_question=None
):
    ranked_results = retrieve_hybrid(
        question,
        model,
        collection,
        bm25,
        chunks,
        bm25_question
    )

    evidence = prepare_agent_evidence(ranked_results, chunks)

    return evidence

def reciprocal_rank_fusion(dense_results, bm25_indices, chunks, k=60):
        rrf_scores = {}

        # Dense contribution
        for rank, chunk_id in enumerate(dense_results["ids"][0], start=1):
            score = 1 / (k + rank)
            rrf_scores[chunk_id] = score

        # BM25 contribution
        for rank, index in enumerate(bm25_indices, start=1):
            chunk_id = chunks[index]["chunk_id"]
            score = 1 / (k + rank)

            if chunk_id in rrf_scores:
                rrf_scores[chunk_id] += score
            else:
                rrf_scores[chunk_id] = score

        # Sort final scores
        ranked_results = sorted(
            rrf_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return ranked_results


def display_rrf_results(ranked_results, chunks):
    print("\n========== HYBRID RRF RETRIEVAL ==========")

    chunks_by_id = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    for rank, (chunk_id, score) in enumerate(ranked_results, start=1):
        chunk = chunks_by_id[chunk_id]

        print(f"\nRank: {rank}")
        print(f"Chunk ID: {chunk_id}")
        print(f"Title: {chunk.get('title', 'N/A')}")
        print(f"RRF Score: {score:.6f}") 
        print(f"Content: {chunk.get('content', 'N/A')}")

if __name__ == "__main__":
    main()