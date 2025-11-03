#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

def main():
    parser = argparse.ArgumentParser(
        description="Convert all PDF slices in a folder to PNG images, grouped per PDF."
    )
    parser.add_argument("pdf_dir", type=Path,
                        help="Path to the folder containing PDF files.")
    parser.add_argument("--dpi", type=int, default=300,
                        help="Render DPI for PNG export (default: 300).")
    parser.add_argument("--ext", nargs="+", default=[".pdf"],
                        help="File extensions to process (default: .pdf).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing PNGs if they already exist.")
    args = parser.parse_args()

    try:
        import fitz  # PyMuPDF
    except ImportError:
        print("ERROR: PyMuPDF is required. Install with: pip install pymupdf", file=sys.stderr)
        sys.exit(1)

    pdf_dir = args.pdf_dir.expanduser().resolve()
    if not pdf_dir.is_dir():
        print(f"ERROR: {pdf_dir} is not a directory.", file=sys.stderr)
        sys.exit(1)

    processed_dir = pdf_dir / "processed"
    processed_dir.mkdir(exist_ok=True, parents=True)

    # Normalise extensions
    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in args.ext}

    pdf_files = sorted([p for p in pdf_dir.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if not pdf_files:
        print(f"No PDF files found in {pdf_dir} with extensions {sorted(exts)}.")
        sys.exit(0)

    print(f"Found {len(pdf_files)} PDF(s) in {pdf_dir}")
    zoom = args.dpi / 72.0  # 72 dpi is PDF default
    mat = fitz.Matrix(zoom, zoom)

    for pdf_path in pdf_files:
        # Subfolder named after the PDF (without .pdf)
        out_subdir = processed_dir / pdf_path.stem
        out_subdir.mkdir(parents=True, exist_ok=True)

        print(f"\nProcessing: {pdf_path.name}")
        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            print(f"  !! Could not open {pdf_path.name}: {e}", file=sys.stderr)
            continue

        n_pages = doc.page_count
        print(f"  Pages: {n_pages}  ->  Output: {out_subdir}")

        for i in range(n_pages):
            page = doc.load_page(i)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            out_png = out_subdir / f"page_{i+1:03d}.png"
            if out_png.exists() and not args.overwrite:
                # Skip existing unless overwrite on
                continue
            pix.save(out_png.as_posix())
        doc.close()

    print("\nAll done ?")

if __name__ == "__main__":
    main()
