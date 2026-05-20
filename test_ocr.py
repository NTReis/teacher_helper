"""
Quick taste test: can a local vision model read the handwritten grade sheets?

Pipeline:
  PDF -> images (one per page) -> Ollama vision model -> JSON text -> stdout

This is NOT the final app. It is a probe to answer one question:
  "Is the model good enough at reading messy handwritten numbers?"

Requirements (install once):
  1. Ollama: https://ollama.com/download  (Mac: drag to Applications, launch)
  2. Pull a vision model:
        ollama pull minicpm-v
     or (bigger, often better, slower):
        ollama pull llama3.2-vision
  3. System tool poppler (needed by pdf2image):
        brew install poppler
  4. Python deps:
        pip install pdf2image ollama

Run:
        python test_ocr.py path/to/file.pdf
"""

import sys
import json
import base64
from io import BytesIO
from pathlib import Path

from pdf2image import convert_from_path
from PIL import ImageOps, ImageEnhance
import ollama


# ---- config ----------------------------------------------------------------

# Change this if you pulled a different model name with `ollama pull <name>`.
MODEL = "gemma4:e4b"

# Higher DPI = sharper digits, bigger image, slower. 400 is good for handwriting.
DPI = 400

# Context window size for the model. Default 2048 too small for a 20-row JSON.
NUM_CTX = 8192

# Prompt: explicit about table dimensions and anti-copy guardrails.
PROMPT = """You are looking at a scanned classroom grade sheet (in Portuguese).
The handwriting is messy. Read carefully, cell by cell.

PAGE STRUCTURE:
- Header contains "Turma" (class code, e.g. "C3") and "Ano" (year, e.g. "3").
- One large table with student rows.

TABLE STRUCTURE (IMPORTANT):
- Column 1: "Nome" (student name)
- Columns 2-13: exactly 12 numeric grade columns
- Column 14 (last, far right): "total"
- Total grade columns per student: 12
- Total student rows: count them on the page; there are about 20.

CRITICAL RULES:
1. Each student's "grades" array MUST contain EXACTLY 12 numbers (or null entries for unreadable cells). Do NOT skip cells. If you can't read a cell, put null in its position so the array still has 12 entries.
2. EVERY ROW IS DIFFERENT. Do NOT copy grades from one row to another. Read each row independently, looking only at that row's cells.
3. Do NOT invent or fill in plausible-looking numbers. Use null for anything you cannot clearly read.
4. The numbers in the column-header row (just under "Nome") are NOT student grades; they are the maximum value for each column (e.g. 50, 50, 30, 35, 35, 20, 20, 30, 30). Ignore that header row when reading student grades.
5. The "total" is the rightmost number on each row (often a percentage like 97.6 or 90.6).

Return ONLY valid JSON in this exact shape, no commentary, no markdown fences:

{
  "turma": "<class code>",
  "ano": "<year>",
  "students": [
    {
      "nome": "<full name as written>",
      "grades": [n, n, n, n, n, n, n, n, n, n, n, n],
      "total": <number or null>
    }
  ]
}
"""


# ---- helpers ---------------------------------------------------------------

def preprocess(img):
    """Boost contrast and sharpness so faint pencil digits become readable."""
    img = img.convert("L")                                # grayscale
    img = ImageOps.autocontrast(img, cutoff=2)            # stretch contrast
    img = ImageEnhance.Sharpness(img).enhance(1.5)        # mild sharpen
    return img.convert("RGB")


def pil_to_bytes(img) -> bytes:
    """Convert a PIL image to PNG bytes for sending to Ollama."""
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def process_page(image, page_num: int) -> dict | None:
    """Send one page image to the model, return parsed JSON (or None on failure)."""
    print(f"\n--- Page {page_num} ---")
    print("Preprocessing image (grayscale + autocontrast + sharpen)...")
    image = preprocess(image)

    print("Sending to model (this can take a minute on first run)...")
    img_bytes = pil_to_bytes(image)

    response = ollama.chat(
        model=MODEL,
        format="json",  # constrain output to valid JSON
        messages=[{
            "role": "user",
            "content": PROMPT,
            "images": [img_bytes],
        }],
        options={
            "temperature": 0.1,   # low = literal, less hallucination
            "num_ctx": NUM_CTX,   # bigger context so JSON isn't truncated
        },
    )

    raw = response["message"]["content"]
    print("\nRaw model output:")
    print(raw)

    # Try to parse JSON. Models sometimes wrap it in ```json ... ``` fences.
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        # strip first and last fence
        cleaned = "\n".join(cleaned.split("\n")[1:-1])
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        print(f"\n[!] Could not parse as JSON: {e}")
        return None


# ---- main ------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python test_ocr.py <path-to-pdf>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1]).expanduser().resolve()
    if not pdf_path.exists():
        print(f"File not found: {pdf_path}")
        sys.exit(1)

    print(f"Loading PDF: {pdf_path}")
    print(f"Using model: {MODEL}")
    print(f"Rendering at {DPI} DPI...")

    pages = convert_from_path(str(pdf_path), dpi=DPI)
    print(f"PDF has {len(pages)} page(s).")

    all_results = []
    for i, page in enumerate(pages, start=1):
        result = process_page(page, i)
        all_results.append(result)

    print("\n\n========== SUMMARY ==========")
    print(json.dumps(all_results, indent=2, ensure_ascii=False))

    with open('output.json', 'w') as f: f.write(all_results)

if __name__ == "__main__":
    main()
