import json
from pathlib import Path

# Project folder
BASE_DIR = Path(__file__).parent

# Input and output files
INPUT_FILE = BASE_DIR / "ain_annexes.json"
OUTPUT_FILE = BASE_DIR / "clean_annexes.json"

# Load the original annex data
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    annexes = json.load(f)

# Process every annex chunk
for annex in annexes:

    # Create image paths using the PDF page numbers
    annex["image_paths"] = [
        f"annex_images/annex_page_{page}.png"
        for page in annex["source_pages"]
    ]

# Save the processed data
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(annexes, f, ensure_ascii=False, indent=2)

print("Total annex chunks:", len(annexes))
print("Saved successfully:", OUTPUT_FILE.name)