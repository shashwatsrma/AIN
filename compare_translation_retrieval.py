
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from compare_retrieval import (
    load_chunks,
    get_chroma_collection,
    load_embedding_model,
    build_bm25_index,
    search_dense,
    search_bm25,
    reciprocal_rank_fusion
)


def translate_to_nepali(query, tokenizer, model):
    tokenizer.src_lang = "eng_Latn"

    inputs = tokenizer(
        query,
        return_tensors="pt",
        truncation=True
    )

    translated_tokens = model.generate(
        **inputs,
        forced_bos_token_id=tokenizer.convert_tokens_to_ids("npi_Deva"),
        max_length=128
    )

    return tokenizer.batch_decode(
        translated_tokens,
        skip_special_tokens=True
    )[0]


def show_results(title, ranked_ids, chunks):
    chunks_by_id = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    print(f"\n========== {title} ==========")

    for rank, chunk_id in enumerate(ranked_ids, start=1):
        chunk = chunks_by_id[chunk_id]

        print(
            f"{rank}. Section {chunk.get('clause_number')} "
            f"- {chunk.get('title')}"
        )


def main():

    chunks = load_chunks()
    collection = get_chroma_collection()
    embedding_model = load_embedding_model()

    bm25, documents = build_bm25_index(chunks)

    question = input("\nEnter your English question: ")

    print("\nLoading NLLB translation model...")

    model_name = "facebook/nllb-200-distilled-600M"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    translation_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    print("NLLB loaded.")

    # Experiment A: Dense only
    dense_results = search_dense(
        embedding_model,
        collection,
        question,
        top_k=5
    )

    dense_ids = dense_results["ids"][0]

    show_results(
        "A. DENSE ONLY",
        dense_ids,
        chunks
    )

    # Experiment B: BM25 with original English query
    bm25_indices, bm25_scores = search_bm25(
        bm25,
        question,
        top_k=10
    )

    bm25_ids = [
        chunks[index]["chunk_id"]
        for index in bm25_indices
    ]

    show_results(
        "B. BM25 ENGLISH ONLY",
        bm25_ids,
        chunks
    )

    # Experiment C: Hybrid without translation
    hybrid_english = reciprocal_rank_fusion(
        dense_results,
        bm25_indices,
        chunks,
        k=60
    )

    hybrid_english_ids = [
        chunk_id for chunk_id, score in hybrid_english
    ]

    show_results(
        "C. HYBRID WITHOUT TRANSLATION",
        hybrid_english_ids,
        chunks
    )

    # Experiment D: Translate query for BM25
    nepali_query = translate_to_nepali(
        question,
        tokenizer,
        translation_model
    )

    print("\nOriginal English query:", question)
    print("NLLB Nepali translation:", nepali_query)

    translated_indices, translated_scores = search_bm25(
        bm25,
        nepali_query,
        top_k=10
    )

    hybrid_translated = reciprocal_rank_fusion(
        dense_results,
        translated_indices,
        chunks,
        k=60
    )

    hybrid_translated_ids = [
        chunk_id for chunk_id, score in hybrid_translated
    ]

    show_results(
        "D. HYBRID WITH NLLB TRANSLATION",
        hybrid_translated_ids,
        chunks
    )


if __name__ == "__main__":
    main()
