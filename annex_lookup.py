import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

ANNEX_FILE = BASE_DIR / "clean_annexes.json"


def load_annexes():
    with open(ANNEX_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def get_annex_images(annex_number):

    annexes = load_annexes()

    # Remove the prefix if present
    annex_number = str(annex_number).strip()
    annex_number = annex_number.replace("अनुसूची-", "").strip()

    images = []

    for annex in annexes:

        if str(annex["annex_number"]) == annex_number:

            images.extend(annex["image_paths"])

    return list(dict.fromkeys(images))


def get_referenced_annex_images(chunks):

    images = []

    for chunk in chunks:

        references = chunk.get("referenced_annexes") or []

        for reference in references:

            images.extend(get_annex_images(reference))

    return list(dict.fromkeys(images))