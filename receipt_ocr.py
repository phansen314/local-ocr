#!/usr/bin/env python3
"""
receipt_ocr.py — Batch receipt OCR via Ollama + Llama 3.2 Vision

Converts scanned PDF receipts to images, sends them to a local
Ollama vision model, and writes structured JSON output.

Requirements:
  - poppler-utils (for pdftoppm):  sudo apt install poppler-utils
  - Ollama running with llama3.2-vision:11b pulled

Usage:
  python receipt_ocr.py ~/receipts/
  python receipt_ocr.py ~/receipts/single_receipt.pdf
  python receipt_ocr.py ~/receipts/ --output ~/receipt_json/
  python receipt_ocr.py ~/receipts/ --dpi 200
"""

import argparse
import base64
import json
import subprocess
import sys
import tempfile
import urllib.request
import urllib.error
from pathlib import Path

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "llama3.2-vision:11b"
DPI = 300

PROMPT = """You are a receipt OCR assistant. Extract the following fields from this receipt image and return ONLY valid JSON with no markdown formatting, no explanation, and no extra text.

Use null for any field you cannot confidently read.

{
  "vendor": {
    "name": null,
    "address": null,
    "phone": null
  },
  "date": null,
  "time": null,
  "subtotal": null,
  "tax": null,
  "tip": null,
  "total": null,
  "payment_method": null,
  "currency": "USD"
}

Rules:
- date format: YYYY-MM-DD
- time format: HH:MM (24h)
- all monetary values as numbers, no dollar signs
- payment_method: "cash", "credit", "debit", "other", or null"""


def pdf_to_png(pdf_path: Path, dpi: int) -> Path:
    """Convert first page of a PDF to a temporary PNG file."""
    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    tmp.close()
    output_prefix = tmp.name.removesuffix(".png")

    result = subprocess.run(
        ["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(pdf_path), output_prefix],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"pdftoppm failed for {pdf_path}: {result.stderr.strip()}")

    png_path = Path(f"{output_prefix}.png")
    if not png_path.exists():
        raise FileNotFoundError(f"Expected output not found: {png_path}")
    return png_path


def encode_image(image_path: Path) -> str:
    """Base64-encode an image file."""
    return base64.b64encode(image_path.read_bytes()).decode("utf-8")


def call_ollama(image_b64: str) -> dict:
    """Send the image to Ollama and return the parsed JSON response."""
    payload = json.dumps({
        "model": MODEL,
        "stream": False,
        "messages": [
            {
                "role": "user",
                "content": PROMPT,
                "images": [image_b64],
            }
        ],
    }).encode("utf-8")

    req = urllib.request.Request(
        OLLAMA_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        raise ConnectionError(
            f"Cannot reach Ollama at {OLLAMA_URL} — is the service running?\n{e}"
        )

    raw_text = data.get("message", {}).get("content", "").strip()

    # Strip markdown fences if the model wraps its output
    if raw_text.startswith("```"):
        raw_text = raw_text.split("\n", 1)[-1]
    if raw_text.endswith("```"):
        raw_text = raw_text.rsplit("```", 1)[0]
    raw_text = raw_text.strip()

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        return {"_raw_response": raw_text, "_parse_error": "Model did not return valid JSON"}


def process_receipt(pdf_path: Path, output_dir: Path, dpi: int) -> None:
    """Full pipeline for a single receipt PDF."""
    print(f"  Converting {pdf_path.name} to PNG @ {dpi} DPI...")
    png_path = pdf_to_png(pdf_path, dpi)

    try:
        print(f"  Sending to {MODEL}...")
        image_b64 = encode_image(png_path)
        result = call_ollama(image_b64)

        # Add source metadata
        result["_source_file"] = pdf_path.name

        output_file = output_dir / f"{pdf_path.stem}.json"
        output_file.write_text(json.dumps(result, indent=2))

        if "_parse_error" in result:
            print(f"  Warning: {pdf_path.name} — model returned non-JSON (saved raw response)")
        else:
            vendor = result.get("vendor", {}).get("name") or "unknown vendor"
            total = result.get("total")
            total_str = f"${total}" if total is not None else "unknown total"
            print(f"  OK {pdf_path.name} -> {vendor}, {total_str}")

    finally:
        png_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Batch receipt OCR via Ollama Vision")
    parser.add_argument("input", type=Path, help="PDF file or directory of PDFs")
    parser.add_argument("--output", "-o", type=Path, default=None,
                        help="Output directory for JSON files (default: same as input)")
    parser.add_argument("--dpi", type=int, default=DPI,
                        help=f"DPI for PDF rendering (default: {DPI})")
    args = parser.parse_args()

    # Gather PDF files
    if args.input.is_file():
        pdfs = [args.input]
    elif args.input.is_dir():
        pdfs = sorted(args.input.glob("*.pdf"))
    else:
        print(f"Error: {args.input} is not a valid file or directory", file=sys.stderr)
        sys.exit(1)

    if not pdfs:
        print(f"No PDF files found in {args.input}", file=sys.stderr)
        sys.exit(1)

    # Set output directory
    output_dir = args.output or (args.input if args.input.is_dir() else args.input.parent)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Processing {len(pdfs)} receipt(s)...\n")

    succeeded = 0
    failed = 0

    for pdf in pdfs:
        try:
            process_receipt(pdf, output_dir, args.dpi)
            succeeded += 1
        except Exception as e:
            print(f"  FAIL {pdf.name} — {e}")
            failed += 1
        print()

    print(f"Done: {succeeded} succeeded, {failed} failed")
    print(f"JSON output in: {output_dir}")


if __name__ == "__main__":
    main()
