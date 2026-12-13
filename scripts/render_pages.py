# -*- coding: utf-8 -*-
"""
Render PDF pages to PNG + export a per-page review sheet for multimodal proofreading.

High-accuracy tier step 1:
  - Render every page to PNG (default 200 DPI, enough for visual reading).
  - Run local PP-OCRv6 to get line boxes/text/conf as a REFERENCE ONLY (not trusted).
  - Detect ruled-table regions as a hint only.
  - Export review_sheet.json grouped by page: png path + ocr lines (id/box/conf/text)
    + table hints. The multimodal agent reads each PNG, ignores OCR errors, and writes
    a trusted content.json (see build_from_content.py).

Usage:
  python render_pages.py INPUT.pdf --workdir DIR [--dpi 200] [--pages 1,3-5]

The visual proofreading itself is done by the agent with the image-reading tool,
NOT by any script. This script only prepares material and the reference底稿.
"""
import argparse
import json
import os
import sys
import time

import fitz  # PyMuPDF

ENGINE_DIR = os.environ.get("PDF2WORD_ENGINE_DIR", "")
if ENGINE_DIR and os.path.isdir(ENGINE_DIR) and ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)


def _load_core():
    """Import helper functions from the sibling main script."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import pdf_to_word as core
    return core


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render PDF pages + review sheet for visual proofreading")
    ap.add_argument("pdf", help="input PDF path")
    ap.add_argument("--workdir", required=True, help="working dir to store pages/ and review_sheet.json")
    ap.add_argument("--dpi", type=int, default=200, help="render DPI (default 200; raise to 300 for tiny print)")
    ap.add_argument("--pages", default="", help="1-based page subset, e.g. 1,3-5 (default all)")
    ap.add_argument("--no-ocr", action="store_true", help="skip local OCR reference (render only)")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)

    pdf = os.path.abspath(args.pdf)
    if not os.path.isfile(pdf):
        print(f"ERROR: not found: {pdf}")
        return 2
    wd = os.path.abspath(args.workdir)
    pages_dir = os.path.join(wd, "pages")
    os.makedirs(pages_dir, exist_ok=True)

    core = _load_core()
    doc = fitz.open(pdf)
    total = len(doc)
    sel = core._parse_page_range(args.pages, total) if args.pages else set(range(total))

    ocr = None
    if not args.no_ocr:
        try:
            ocr = core.build_ocr(medium=True)
        except Exception as e:
            print(f"WARN: local OCR unavailable, render only: {e}")
            ocr = None

    sheet = {
        "pdf": pdf,
        "total_pages": total,
        "dpi": args.dpi,
        "ocr_engine": "PP-OCRv6-medium (REFERENCE ONLY - do not trust text)" if ocr else "none",
        "pages": [],
    }
    t0 = time.time()
    for idx in range(total):
        if idx not in sel:
            continue
        page = doc[idx]
        zoom = args.dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        png_name = f"p{idx+1:03d}.png"
        png_path = os.path.join(pages_dir, png_name)
        pix.save(png_path)

        entry = {
            "page": idx + 1,
            "png": os.path.relpath(png_path, wd).replace("\\", "/"),
            "width": pix.width,
            "height": pix.height,
            "ocr_lines": [],
            "table_hints": [],
        }
        if ocr:
            try:
                # OCR at the rendered scale: render once via core at 300 for consistent boxes,
                # but simpler & consistent: OCR directly on the saved PNG.
                res = ocr(png_path)
                boxes = core._as_list(getattr(res, "boxes", None))
                txts = core._as_list(getattr(res, "txts", None))
                scores = core._as_list(getattr(res, "scores", None))
                for li, (box, txt) in enumerate(zip(boxes, txts)):
                    if not str(txt).strip():
                        continue
                    xs = [p[0] for p in box]
                    ys = [p[1] for p in box]
                    sc = 0.0
                    if li < len(scores):
                        try:
                            sc = float(scores[li])
                        except (TypeError, ValueError):
                            sc = 0.0
                    entry["ocr_lines"].append({
                        "id": f"p{idx+1}l{len(entry['ocr_lines'])+1}",
                        "box": [round(min(xs), 1), round(min(ys), 1),
                                round(max(xs), 1), round(max(ys), 1)],
                        "conf": round(sc, 3),
                        "text": str(txt),
                    })
            except Exception as e:
                if args.debug:
                    print(f"[page {idx+1}] OCR failed: {e}")
            # table region hint (own render at 300 dpi for detection quality)
            try:
                img300 = core._render(page, dpi=300)
                for (x0, y0, x1, y1) in core._detect_table_boxes(img300):
                    s = args.dpi / 300.0
                    entry["table_hints"].append({
                        "box": [round(x0*s, 1), round(y0*s, 1), round(x1*s, 1), round(y1*s, 1)]
                    })
            except Exception:
                pass
        sheet["pages"].append(entry)
        if args.debug:
            print(f"[page {idx+1}] -> {png_name} ({pix.width}x{pix.height}), "
                  f"{len(entry['ocr_lines'])} ocr lines, {len(entry['table_hints'])} table hints")

    sheet_path = os.path.join(wd, "review_sheet.json")
    with open(sheet_path, "w", encoding="utf-8") as f:
        json.dump(sheet, f, ensure_ascii=False, indent=2)

    print(f"OK -> {sheet_path}")
    print(f"pages_rendered={len(sheet['pages'])} elapsed={time.time()-t0:.1f}s")
    print("NEXT: agent reads each pages/pNNN.png visually, writes content.json, "
          "then runs build_from_content.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
