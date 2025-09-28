# main.py
# -------------------------------
# Minimal PDF text extractor with OCR fallback (cross‑platform)
#
# Install deps:
#   pip install PyPDF2 pdf2image pytesseract
#
# Windows notes:
#   1) Install Poppler and set its "bin" path below OR add to PATH:
#      https://github.com/oschwartz10612/poppler-windows/releases/
#   2) Install Tesseract OCR and ensure tesseract.exe is on PATH:
#      https://github.com/UB-Mannheim/tesseract/wiki
#
# Usage:
#   python main.py --pdf compscience10.pdf --lang eng
#   # For English + Nepali OCR:
#   python main.py --pdf RS3668_COMPUTER-SCIENCE-GRADE-9.pdf --lang "eng+nep"

import os
import io
import csv
import json
import argparse
from pathlib import Path

# Text-layer extraction
from PyPDF2 import PdfReader

# OCR fallback
from pdf2image import convert_from_path
import pytesseract

def extract_pdf(
    pdf_path: str,
    out_dir: str = "out",
    ocr_lang: str = "eng",
    min_text_chars_for_direct: int = 40,
    dpi: int = 300,
    poppler_path: str | None = None
):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    pages_dir = Path(out_dir) / "pages"
    pages_dir.mkdir(exist_ok=True)

    # Try to open PDF
    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    print(f"[i] Processing: {pdf_path}  |  Pages: {total_pages}")

    rows = []
    all_text_parts = []

    for idx in range(total_pages):
        page_no = idx + 1
        print(f" - Page {page_no}/{total_pages} ...", end="", flush=True)

        # 1) Try direct text extraction
        page = reader.pages[idx]
        direct_text = page.extract_text() or ""
        direct_text = direct_text.strip()

        if len(direct_text) >= min_text_chars_for_direct:
            text = direct_text
            method = "direct"
        else:
            # 2) OCR fallback for this page only
            imgs = convert_from_path(
                pdf_path,
                dpi=dpi,
                first_page=page_no,
                last_page=page_no,
                poppler_path=poppler_path
            )
            img = imgs[0]
            text = pytesseract.image_to_string(img, lang=ocr_lang)
            text = text.strip()
            method = "ocr"

        # Save per‑page .txt
        page_txt_path = pages_dir / f"page_{page_no:03d}.txt"
        page_txt_path.write_text(text, encoding="utf-8")

        # Collect stats
        word_count = len(text.split())
        char_count = len(text)
        rows.append({
            "page_number": page_no,
            "method": method,
            "word_count": word_count,
            "char_count": char_count
        })
        all_text_parts.append(f"--- Page {page_no} [{method}] ---\n{text}\n")

        print(f" {method}  ({word_count} words)")

    # Write combined text
    (Path(out_dir) / "all_text.txt").write_text("\n".join(all_text_parts), encoding="utf-8")

    # Write CSV
    with open(Path(out_dir) / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["page_number", "method", "word_count", "char_count"])
        writer.writeheader()
        writer.writerows(rows)

    # Summary JSON
    total_words = sum(r["word_count"] for r in rows)
    total_chars = sum(r["char_count"] for r in rows)
    methods_used = {}
    for r in rows:
        methods_used[r["method"]] = methods_used.get(r["method"], 0) + 1

    summary = {
        "pdf": os.path.abspath(pdf_path),
        "pages": total_pages,
        "pages_with_direct": int(methods_used.get("direct", 0)),
        "pages_with_ocr": int(methods_used.get("ocr", 0)),
        "total_words": int(total_words),
        "total_characters": int(total_chars),
        "output_dir": str(Path(out_dir).resolve())
    }
    with open(Path(out_dir) / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n[i] Done.")
    print(f"    - Combined text: {Path(out_dir) / 'all_text.txt'}")
    print(f"    - Per-page text: {pages_dir}")
    print(f"    - CSV:           {Path(out_dir) / 'results.csv'}")
    print(f"    - Summary:       {Path(out_dir) / 'summary.json'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text from PDF with OCR fallback per page.")
    parser.add_argument("--pdf", required=True, help="Path to PDF file")
    parser.add_argument("--out", default="out", help="Output folder")
    parser.add_argument("--lang", default="eng", help="Tesseract language(s), e.g., 'eng' or 'eng+nep'")
    parser.add_argument("--dpi", type=int, default=300, help="DPI for OCR images")
    parser.add_argument("--min_direct_chars", type=int, default=40, help="Min chars to accept direct text over OCR")
    parser.add_argument(
        "--poppler",
        default=os.environ.get("POPPLER_PATH", None),
        help="Poppler bin path (Windows). If set, passed to pdf2image."
    )
    args = parser.parse_args()

    extract_pdf(
        pdf_path=args.pdf,
        out_dir=args.out,
        ocr_lang=args.lang,
        min_text_chars_for_direct=args.min_direct_chars,
        dpi=args.dpi,
        poppler_path=args.poppler or None
    )
