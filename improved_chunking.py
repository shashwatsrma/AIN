import json
import re

INPUT_FILE = "all_chunks_with_summaries.json"

OUTPUT_FILE = "improved_chunks.json"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print("Total original chunks:", len(chunks))

SUBSECTION_PATTERN = r'\([०-९]+\)'

REFERENCE_PATTERN = r'उपदफा\s*\([०-९]+\)(?:\s*(?:र|वा|तथा)\s*\([०-९]+\))*'

def mask_references(text):
    return re.sub(
        REFERENCE_PATTERN,
        lambda match: " " * len(match.group()),
        text
    )


def find_subsections(text):
    masked_text = mask_references(text)

    matches = list(re.finditer(SUBSECTION_PATTERN, masked_text))

    return matches

def split_subsections(text):
    matches = find_subsections(text)

    if not matches:
        return [text]

    parts = []

    intro = text[:matches[0].start()].strip()

    if intro:
        parts.append(intro)

    for i, match in enumerate(matches):
        start = match.start()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)

        parts.append(text[start:end].strip())

    return parts

LETTERED_CLAUSE_PATTERN = r'\((?:[क-ह]|क्ष|त्र|ज्ञ[०-९]*)\)'

def find_lettered_clauses(text):

    reference_pattern = (
        r'(?:खण्ड|उपखण्ड)\s*'
        r'\((?:[क-ह]|क्ष|त्र|ज्ञ[०-९]*)\)'
    )

    masked_text = re.sub(
        reference_pattern,
        lambda match: " " * len(match.group()),
        text
    )

    matches = list(
        re.finditer(LETTERED_CLAUSE_PATTERN, masked_text)
    )

    return matches

def split_lettered_clauses(text):
    matches = find_lettered_clauses(text)

    if not matches:
        return text, []

    intro = text[:matches[0].start()].strip()

    parts = []

    for i, match in enumerate(matches):
        start = match.start()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)

        parts.append(text[start:end].strip())

    return intro, parts



def generate_improved_chunk(chunk):

    # Keep non-legal chunks unchanged
    if chunk.get("content_type") != "clause":
        return [chunk.copy()]

    original_text = chunk["content"]

    subsections = split_subsections(original_text)

    section_intro = ""

    # Separate the common section introduction
    if find_subsections(original_text):
        if not re.match(SUBSECTION_PATTERN, subsections[0]):
            section_intro = subsections.pop(0)

    improved_chunks = []

    for subsection in subsections:

        # Extract subsection number
        match = re.match(SUBSECTION_PATTERN, subsection)

        sub_number = None

        if match:
            sub_number = match.group()[1:-1]

        intro, lettered_parts = split_lettered_clauses(subsection)

        # Case 1: Subsection contains lettered clauses
        if lettered_parts:

            for part in lettered_parts:

                letter_match = re.match(
                    LETTERED_CLAUSE_PATTERN, part
                )

                letter = None

                if letter_match:
                    letter = letter_match.group()

                new_chunk = chunk.copy()

                new_chunk["chunk_id"] = (
                    f"{chunk['chunk_id']}_part_{len(improved_chunks) + 1}"
                )

                new_chunk["subclause_number"] = sub_number
                new_chunk["lettered_subheading"] = letter

                context = [section_intro, intro, part]

                new_chunk["content"] = " ".join(
                    text for text in context if text
                )

                new_chunk["summary"] = ""

                improved_chunks.append(new_chunk)

        # Case 2: No lettered clauses
        else:

            new_chunk = chunk.copy()

            new_chunk["chunk_id"] = (
                f"{chunk['chunk_id']}_part_{len(improved_chunks) + 1}"
            )

            new_chunk["subclause_number"] = sub_number

            new_chunk["content"] = " ".join(
                text for text in [section_intro, subsection] if text
            )

            new_chunk["summary"] = ""

            improved_chunks.append(new_chunk)

    return improved_chunks


improved_chunks = []

for chunk in chunks:
    new_chunks = generate_improved_chunk(chunk)
    improved_chunks.extend(new_chunks)

print("\n========== GENERATION REPORT ==========")
print("Original chunks:", len(chunks))
print("Improved chunks:", len(improved_chunks))

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(
        improved_chunks,
        f,
        ensure_ascii=False,
        indent=2
    )

print("Saved to:", OUTPUT_FILE)



print("\n========== TEXT PRESERVATION CHECK ==========")

failed = []

for original in chunks:

    if original.get("content_type") != "clause":
        continue

    children = generate_improved_chunk(original)

    subsections = split_subsections(original["content"])

    for subsection in subsections:

        intro, parts = split_lettered_clauses(subsection)

        if parts:
            for part in parts:
                if not any(part in child["content"] for child in children):
                    failed.append(original["chunk_id"])
        else:
            if not any(subsection in child["content"] for child in children):
                failed.append(original["chunk_id"])

print("Failed chunks:", len(failed))
print("Failed IDs:", failed)