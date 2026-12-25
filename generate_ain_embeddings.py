
"""
generate_ain_embeddings.py

Generates BGE-M3 dense embeddings for the AIN legal-document chunks.

Embedding input:
    title + content

Input:
    all_chunks_with_summaries.json

Output:
    chunks_with_embeddings.json

Each generated embedding is added to its original chunk record.
"""

import json
import torch

from pathlib import Path
from FlagEmbedding import BGEM3FlagModel


# =========================================================
# 1. SETTINGS
# =========================================================

# Get the folder where this Python file is located.
BASE_DIR = Path(__file__).resolve().parent

# Input and output files.
INPUT_FILE = BASE_DIR / "all_chunks_with_summaries.json"
OUTPUT_FILE = BASE_DIR / "chunks_with_embeddings.json"

# Number of texts processed together.
BATCH_SIZE = 4

# Maximum number of tokens the model processes per text.
MAX_LENGTH = 2048

# Expected BGE-M3 dense embedding dimension.
EXPECTED_DIMENSION = 1024


# =========================================================
# 2. CHECK PYTORCH AND GPU
# =========================================================

print("=" * 65)
print("AIN LEGAL DOCUMENT EMBEDDING GENERATION")
print("=" * 65)

print("PyTorch version:", torch.__version__)

if torch.cuda.is_available():

    print("CUDA available: YES")
    print("GPU:", torch.cuda.get_device_name(0))

    USE_FP16 = True

else:

    print("CUDA available: NO")
    print("Using CPU.")

    USE_FP16 = False


# =========================================================
# 3. CHECK INPUT FILE
# =========================================================

if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE}"
    )

print("\nInput file:", INPUT_FILE.name)
print("Output file:", OUTPUT_FILE.name)


# =========================================================
# 4. LOAD ALL CHUNKS
# =========================================================

print("\nLoading AIN chunks...")

with open(
    INPUT_FILE,
    "r",
    encoding="utf-8"
) as file:

    all_chunks = json.load(file)


if not isinstance(all_chunks, list):

    raise ValueError(
        "Input JSON must contain a list of chunks."
    )


if not all_chunks:

    raise ValueError(
        "The input JSON contains no chunks."
    )


print("Total chunks loaded:", len(all_chunks))


# =========================================================
# 5. VALIDATE CHUNKS AND PREPARE EMBEDDING TEXT
# =========================================================

print("\nPreparing embedding texts...")

texts = []
valid_chunks = []

skipped_chunks = []
seen_chunk_ids = set()

for chunk in all_chunks:

    # -----------------------------------------------------
    # Check that each chunk is a dictionary.
    # -----------------------------------------------------

    if not isinstance(chunk, dict):

        raise ValueError(
            "A chunk is not a valid JSON object."
        )


    # -----------------------------------------------------
    # Get the chunk ID.
    # -----------------------------------------------------

    chunk_id = chunk.get("chunk_id")


    if not chunk_id:

        raise ValueError(
            "A chunk is missing its chunk_id."
        )


    # -----------------------------------------------------
    # Check for duplicate chunk IDs.
    # -----------------------------------------------------

    if chunk_id in seen_chunk_ids:

        raise ValueError(
            f"Duplicate chunk_id found: {chunk_id}"
        )

    seen_chunk_ids.add(chunk_id)


    # -----------------------------------------------------
    # Extract title and content.
    # -----------------------------------------------------

    title = (
        chunk.get("title") or ""
    ).strip()

    content = (
        chunk.get("content") or ""
    ).strip()


    # -----------------------------------------------------
    # Skip chunks with empty content.
    # -----------------------------------------------------

    if not content:

        print(
            f"Skipping {chunk_id}: content is empty."
        )

        skipped_chunks.append(chunk_id)

        continue


    # -----------------------------------------------------
    # Combine title and content.
    #
    # This is the exact text sent to BGE-M3.
    # -----------------------------------------------------

    combined_text = f"{title}\n{content}".strip()


    # -----------------------------------------------------
    # Store the text and its original chunk together.
    # -----------------------------------------------------

    texts.append(combined_text)

    valid_chunks.append(chunk)


print("\nPreparation completed.")

print("Valid chunks:", len(valid_chunks))
print("Skipped chunks:", len(skipped_chunks))


if not texts:

    raise ValueError(
        "No valid texts were found for embedding."
    )


# =========================================================
# 6. DISPLAY A SAMPLE EMBEDDING TEXT
# =========================================================

print("\n" + "=" * 65)
print("SAMPLE TEXT THAT WILL BE EMBEDDED")
print("=" * 65)

print(texts[0][:1500])

print("\n" + "=" * 65)


# =========================================================
# 7. LOAD BGE-M3 MODEL
# =========================================================

print("\nLoading BAAI/bge-m3...")

model = BGEM3FlagModel(
    "BAAI/bge-m3",
    use_fp16=USE_FP16
)

print("BGE-M3 model loaded successfully.")


# =========================================================
# 8. GENERATE DENSE EMBEDDINGS
# =========================================================

print("\nGenerating dense embeddings...")

print("Batch size:", BATCH_SIZE)
print("Maximum token length:", MAX_LENGTH)

output = model.encode(
    texts,

    batch_size=BATCH_SIZE,

    max_length=MAX_LENGTH,

    return_dense=True,

    return_sparse=False,

    return_colbert_vecs=False
)


dense_vectors = output["dense_vecs"]


# ---------------------------------------------------------
# Verify the number of generated vectors.
# ---------------------------------------------------------

if len(dense_vectors) != len(valid_chunks):

    raise ValueError(
        "The number of embeddings does not match "
        "the number of valid chunks."
    )


# ---------------------------------------------------------
# Verify embedding dimensions.
# ---------------------------------------------------------

embedding_dimension = len(dense_vectors[0])

if embedding_dimension != EXPECTED_DIMENSION:

    raise ValueError(
        f"Unexpected embedding dimension: "
        f"{embedding_dimension}. "
        f"Expected: {EXPECTED_DIMENSION}."
    )


print("\nEmbedding generation completed.")

print("Generated embeddings:", len(dense_vectors))
print("Embedding dimension:", embedding_dimension)


# =========================================================
# 9. ATTACH EMBEDDINGS TO ORIGINAL CHUNKS
# =========================================================

print("\nAttaching embeddings to original chunks...")

for chunk, vector in zip(
    valid_chunks,
    dense_vectors
):

    # Convert the NumPy vector into a normal Python list.
    # This makes it possible to save the vector as JSON.

    chunk["embedding"] = vector.tolist()


print("Embeddings successfully attached.")


# =========================================================
# 10. VERIFY A GENERATED EMBEDDING
# =========================================================

print("\n" + "=" * 65)
print("VERIFYING FIRST EMBEDDED CHUNK")
print("=" * 65)

first_chunk = valid_chunks[0]

print("Chunk ID:", first_chunk["chunk_id"])

print("Title:", first_chunk.get("title", ""))

print(
    "Embedding exists:",
    "embedding" in first_chunk
)

print(
    "Embedding dimension:",
    len(first_chunk["embedding"])
)

print(
    "First five embedding values:",
    first_chunk["embedding"][:5]
)


# =========================================================
# 11. SAVE THE COMPLETE CHUNK LIST
# =========================================================

print("\nSaving embedded chunks...")

# Write to a temporary file first.
# This helps avoid leaving a partially written output file
# if saving is interrupted.

TEMP_FILE = OUTPUT_FILE.with_suffix(".tmp")

with open(
    TEMP_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        all_chunks,
        file,
        ensure_ascii=False,
        indent=2
    )


# Replace the output file only after saving succeeds.
TEMP_FILE.replace(OUTPUT_FILE)


# =========================================================
# 12. FINAL VERIFICATION
# =========================================================

embedded_count = sum(
    1 for chunk in all_chunks
    if "embedding" in chunk
)

print("\n" + "=" * 65)
print("EMBEDDING GENERATION SUCCESSFUL")
print("=" * 65)

print("Total original chunks:", len(all_chunks))

print("Chunks with embeddings:", embedded_count)

print("Skipped chunks:", len(skipped_chunks))

print("Embedding dimension:", embedding_dimension)

print("Output file:", OUTPUT_FILE)

print("\nEach embedded chunk contains:")

print("  - Original chunk ID")
print("  - Chapter and clause information")
print("  - Original title")
print("  - Original content")
print("  - Original summary")
print("  - 1024-dimensional BGE-M3 embedding")

print("\nDone!")
