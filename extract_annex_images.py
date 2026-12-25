import pymupdf
from pathlib import Path

# Get the project folder
BASE_DIR = Path(__file__).parent

# PDF file location
PDF_PATH = BASE_DIR / "a.pdf"

# Output folder
OUTPUT_DIR = BASE_DIR / "annex_images"
OUTPUT_DIR.mkdir(exist_ok=True)

# Open the PDF
doc = pymupdf.open(PDF_PATH)

# Extract PDF pages 58 to 74
for page_num in range(58, 75):

    page = doc[page_num - 1]

    # Convert page into a high-quality image
    pix = page.get_pixmap(dpi=200)

    # Save the image
    image_path = OUTPUT_DIR / f"annex_page_{page_num}.png"
    pix.save(image_path)

    print(f"Saved: {image_path.name}")

# Close the PDF
doc.close()

print("All annex pages extracted successfully!")