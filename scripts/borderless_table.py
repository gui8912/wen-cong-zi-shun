# -*- coding: utf-8 -*-
"""Borderless (no ruling lines) table reconstruction from OCR detection boxes.

WHY THIS EXISTS
---------------
The ruled-table detector in ``pdf_to_word.py`` finds tables by projecting long
horizontal/vertical lines. Tables printed *without* frame lines (booktabs style,
statistical reports, forms with only whitespace between columns) therefore fall
through and get emitted as loose body text, one line per row -- destroying the
column structure.

STRATEGY (ported from marker)
-----------------------------
Instead of one heuristic, generate SEVERAL candidate column grids and pick the
best with a deterministic scoring function:

  * ``span`` grids -- K = modal token count per row; cut points = midpoints of
    per-column median x0 over rows that have exactly K tokens.
  * ``proj`` grids  -- whitespace-gap projection at three row-coverage
    thresholds (1% / 3% / 10%): an x position belongs to a column iff covered by
    a token in more than that fraction of rows.

Then ``_score_grid`` rates each candidate on five signals: column type purity,
compound-cell penalty, fill rate, header-column-count agreement, and
tokens-per-cell (double weight). Highest score wins.

ADAPTATION NOTES (vs. upstream)
-------------------------------
Upstream works on pdftext character spans in PDF points. This version consumes
OCR boxes ``(text, x0, x1)`` in *pixels at whatever DPI the page was rendered*,
so every upstream absolute constant is re-expressed relative to the observed
median row height or average column width. Same behaviour, DPI-independent.

ATTRIBUTION (Apache-2.0 requires retention)
-------------------------------------------
Portions of this file are adapted from marker
(https://github.com/datalab-to/marker), file ``marker/processors/table_recon.py``,
Copyright (c) Datalab, licensed under the Apache License, Version 2.0.
You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
Modifications: input changed from pdftext spans to OCR boxes; absolute
point-based constants made relative to row height / column width; PDF-text
tokenizer and HTML emitter replaced by row-list output.
"""
import re
from collections import Counter, defaultdict
from statistics import median

MIN_CELLS_PER_ROW = 2   # a "data row" has >= this many tokens
MIN_TABLE_ROWS = 3      # need at least this many data rows to call it a table
PROJ_FRACS = (0.01, 0.03, 0.10)

_PUA = re.compile("[\ue000-\uf8ff\ufffd]")
_C0_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
# TOC dot leaders / form underscore runs are not cells: gridding them explodes
# the column count. Dropped before reconstruction.
_LEADER_ONLY = re.compile(r"^(?:[.·•…_\-—\s]{3,})$")
_NUMISH = re.compile(r"^-?[\d,.\s]*\d[\d,.\s]*%?$")
_NUM_TOK = re.compile(r"-?[\d,]+(?:\.\d+)?%?")
_YEAR = re.compile(r"^(?:19|20)\d\d$")
_PCTISH = re.compile(r"(?:less than|to less|%|％)")
_SYMBOL_ONLY = re.compile(r"^[^\w]{1,2}$")


def _pairwise(seq):
    seq = list(seq)
    return list(zip(seq, seq[1:]))


def _clean(token: str) -> str:
    return _C0_CTRL.sub("", token or "").strip()


# --------------------------------------------------------------------------- #
# row grouping: OCR boxes -> [(spans, y0, y1)]
# --------------------------------------------------------------------------- #
def group_ocr_rows(items):
    """Group OCR detection boxes into visual rows.

    ``items``: iterable of ``(text, x0, y0, x1, y1)``.
    Returns ``[(spans, y0, y1)]`` with ``spans = [(text, x0, x1)]`` sorted by x,
    rows sorted by y. A box joins the current row when its vertical centre is
    within ``0.55 * median_box_height`` of the row's centre; the threshold is
    derived from the data so it works at any DPI / font size.
    """
    boxes = []
    for text, x0, y0, x1, y1 in items:
        t = _clean(text)
        if not t or _LEADER_ONLY.match(t):
            continue
        boxes.append((t, float(x0), float(y0), float(x1), float(y1)))
    if not boxes:
        return []

    heights = sorted(b[4] - b[2] for b in boxes)
    med_h = heights[len(heights) // 2] or 1.0
    tol = max(2.0, med_h * 0.55)

    boxes.sort(key=lambda b: ((b[2] + b[4]) / 2.0, b[0]))
    rows = []           # list of dicts: centre, y0, y1, spans
    for t, x0, y0, x1, y1 in boxes:
        cy = (y0 + y1) / 2.0
        if rows and abs(cy - rows[-1]["cy"]) <= tol:
            r = rows[-1]
            r["spans"].append((t, x0, x1))
            r["y0"] = min(r["y0"], y0)
            r["y1"] = max(r["y1"], y1)
            r["cy"] = (r["cy"] + cy) / 2.0
        else:
            rows.append({"cy": cy, "y0": y0, "y1": y1, "spans": [(t, x0, x1)]})

    out = []
    for r in rows:
        spans = sorted(r["spans"], key=lambda s: s[1])
        out.append((spans, round(r["y0"], 1), round(r["y1"], 1)))
    return out


# --------------------------------------------------------------------------- #
# garble gate
# --------------------------------------------------------------------------- #
def _garble_ok(rows) -> bool:
    """Reject only on a high fraction of private-use / replacement glyphs."""
    text = " ".join(t for spans, _, _ in rows[:40] for t, _, _ in spans)
    if not text:
        return False
    return len(_PUA.findall(text)) / len(text) <= 0.02


# --------------------------------------------------------------------------- #
# header band split
# --------------------------------------------------------------------------- #
def _numfrac(spans) -> float:
    return sum(1 for t, _, _ in spans if _NUMISH.match(t)) / max(len(spans), 1)


def _find_header_band(rows):
    """y of the first DATA row (span-rich AND numeric-majority).

    Everything above it is the header band. ``None`` when the table has no
    numeric transition (e.g. all-text tables).
    """
    ys = [y0 for spans, y0, _ in rows
          if len(spans) >= MIN_CELLS_PER_ROW and _numfrac(spans) > 0.5]
    return min(ys) if ys else None


# --------------------------------------------------------------------------- #
# grid candidates
# --------------------------------------------------------------------------- #
def _grid_span(rows, bucket: str):
    """Span grid: K = modal token count; cuts = midpoints of per-column median x0."""
    if len(rows) < MIN_TABLE_ROWS:
        return None
    k = Counter(len(r) for r in rows).most_common(1)[0][0]
    if k < 2:
        return None
    anchors = [r for r in rows if len(r) == k]
    if len(anchors) < 3:
        return None
    col_x = [median(a[j][1] for a in anchors) for j in range(k)]
    cut_xs = [(col_x[j] + col_x[j + 1]) / 2 for j in range(k - 1)]

    grid, counts = [], []
    for row in rows:
        cells, cnts = [""] * k, [0] * k
        for t, x0, x1 in row:
            pos = x0 if bucket == "x0" else (x0 + x1) / 2
            c = min(sum(1 for cx in cut_xs if pos >= cx), k - 1)
            cells[c] = f"{cells[c]} {t}".strip() if cells[c] else t
            cnts[c] += 1
        grid.append(cells)
        counts.append(cnts)
    return k, cut_xs, grid, counts


def _grid_proj(rows, frac: float, gap_min: float):
    """Whitespace-gap projection grid at coverage threshold ``frac``."""
    if len(rows) < MIN_TABLE_ROWS:
        return None
    lo = min(x0 for r in rows for _, x0, _ in r)
    hi = max(x1 for r in rows for _, _, x1 in r)
    n = int(hi - lo) + 2
    if n <= 0 or n > 20000:
        return None
    cov = [0] * n
    for r in rows:
        for _, x0, x1 in r:
            for i in range(max(0, int(x0 - lo)), min(int(x1 - lo) + 1, n)):
                cov[i] += 1
    thr = frac * len(rows)
    runs, i = [], 0
    while i < n:
        if cov[i] > thr:
            j = i
            while j < n and cov[j] > thr:
                j += 1
            runs.append((lo + i, lo + j))
            i = j
        else:
            i += 1
    if not runs:
        return None
    cols = [runs[0]]
    for c in runs[1:]:
        if c[0] - cols[-1][1] < gap_min:
            cols[-1] = (cols[-1][0], c[1])
        else:
            cols.append(c)
    k = len(cols)
    if k < 2:
        return None
    cut_xs = [(cols[j][1] + cols[j + 1][0]) / 2 for j in range(k - 1)]

    grid, counts = [], []
    for row in rows:
        cells, cnts = [""] * k, [0] * k
        for t, x0, x1 in row:
            best, bo = None, 0.0
            for j, (c0, c1) in enumerate(cols):
                o = max(0.0, min(x1, c1) - max(x0, c0))
                if o > bo:
                    best, bo = j, o
            if best is None:
                cx = (x0 + x1) / 2
                best = min(range(k),
                           key=lambda j: abs((cols[j][0] + cols[j][1]) / 2 - cx))
            cells[best] = f"{cells[best]} {t}".strip() if cells[best] else t
            cnts[best] += 1
        grid.append(cells)
        counts.append(cnts)
    return k, cut_xs, grid, counts


def _candidates(rows, gap_min: float) -> dict:
    out = {}
    for bucket in ("x0", "center"):
        g = _grid_span(rows, bucket)
        if g:
            out[f"span-{bucket}"] = g
    for frac in PROJ_FRACS:
        g = _grid_proj(rows, frac, gap_min)
        if g:
            out[f"proj-{int(frac * 100)}"] = g
    return out


# --------------------------------------------------------------------------- #
# deterministic judge
# --------------------------------------------------------------------------- #
def _cell_class(c: str) -> str:
    c = (c or "").strip()
    if not c:
        return "empty"
    if _YEAR.match(c):
        return "year"
    if _NUMISH.match(c):
        return "num"
    if _PCTISH.search(c):
        return "range"
    return "text"


def _score_grid(k, grid, counts, n_header_cells) -> float:
    """Composite score in [0,1].

    Five signals: type purity, compound-cell penalty, fill, header-count
    agreement, tokens-per-cell (double weight). A body paragraph cut into
    arbitrary OCR tokens scores badly here -- its columns have no type purity
    and its token counts vary per row.
    """
    nonempty = [c for r in grid for c in r if c.strip()]
    if not nonempty:
        return 0.0
    fill = len(nonempty) / max(k * len(grid), 1)
    compound = sum(
        1 for c in nonempty
        if len(_NUM_TOK.findall(c)) >= 2
        and _cell_class(c) == "text"
        and sum(ch.isdigit() for ch in c) > len(c) * 0.4
    )
    no_compound = 1 - compound / len(nonempty)
    purs = []
    for j in range(k):
        cc = Counter(_cell_class(r[j]) for r in grid)
        cc.pop("empty", None)
        if cc:
            purs.append(cc.most_common(1)[0][1] / sum(cc.values()))
    purity = sum(purs) / len(purs) if purs else 0.0
    hdr = 0.5 if n_header_cells is None else max(0.0, 1 - abs(n_header_cells - k) / k)
    occ = [c for row in counts for c in row if c > 0]
    one_span = sum(1 for c in occ if c == 1) / max(len(occ), 1)
    return (purity + no_compound + fill + hdr + 2 * one_span) / 6


def _pick_winner(cands: dict, n_header_cells):
    best_name, best, best_score = None, None, -1.0
    for name, (k, cut_xs, grid, counts) in cands.items():
        s = _score_grid(k, grid, counts, n_header_cells)
        if s > best_score:
            best_name, best, best_score = name, (k, cut_xs, grid, counts), s
    return best_name, best, best_score


# --------------------------------------------------------------------------- #
# headers + wrapped lines + marker columns
# --------------------------------------------------------------------------- #
def _full_intervals(cut_xs):
    return _pairwise([-1e18, *cut_xs, 1e18])


def _grid_width(rows) -> float:
    """Horizontal extent of the region. ``rows`` is ``[(spans, y0, y1)]``."""
    xs0, xs1 = [], []
    for spans, _y0, _y1 in rows:
        for _t, x0, x1 in spans:
            xs0.append(x0)
            xs1.append(x1)
    if not xs0:
        return 1.0
    return max(1.0, max(xs1) - min(xs0))


def _stitch_band_headers(band, cut_xs, k, avg_w):
    """Assign header-band tokens to columns by centre; stitch top-to-bottom."""
    full = _full_intervals(cut_xs)
    parts = defaultdict(list)
    for spans, _y0 in sorted(band, key=lambda t: t[1]):
        for t, x0, x1 in spans:
            if (x1 - x0) > 2.5 * avg_w:
                continue
            cx = (x0 + x1) / 2
            j = next((j for j, (f0, f1) in enumerate(full) if f0 <= cx < f1), None)
            if j is not None:
                parts[j].append(t)
    names = [" ".join(parts[j]) if parts.get(j) else "" for j in range(k)]
    return names, sum(1 for j in range(k) if parts.get(j))


def _attach_wrapped_lines(rows, first_data_y, grid_y, cut_xs, avg_w):
    """Merge short mid-table lines (wrapped cell continuations) into the row above.

    Only text-class tokens land in text-majority columns; numeric tokens are
    never attached.
    """
    full = _full_intervals(cut_xs)
    k = len(cut_xs) + 1
    col_texty = []
    for j in range(k):
        vals = [cells[j] for cells, _ in grid_y if cells[j].strip()]
        texty = sum(1 for v in vals if _cell_class(v) == "text")
        col_texty.append(bool(vals) and texty >= 0.5 * len(vals))

    for spans, y0, _y1 in sorted(rows, key=lambda t: t[1]):
        if y0 < first_data_y or len(spans) >= MIN_CELLS_PER_ROW:
            continue
        above = [i for i, g in enumerate(grid_y) if g[1] <= y0]
        if not above:
            continue
        ti = above[-1]
        for t, x0, x1 in spans:
            if (x1 - x0) > 2.5 * avg_w:
                continue
            cx = (x0 + x1) / 2
            j = next((j for j, (f0, f1) in enumerate(full) if f0 <= cx < f1), None)
            if j is None or not col_texty[j] or _cell_class(t) != "text":
                continue
            target = grid_y[ti][0]
            target[j] = f"{target[j]} {t}".strip() if target[j] else t


def _merge_marker_columns(names, grid):
    """Fold all-symbol columns (checkboxes / bullets / tick marks) into their
    right neighbour: keeping them separate splits "(box) CODE" across two cells
    and shifts the header row out of alignment."""
    if not grid:
        return names, grid
    k = len(grid[0])
    j = 0
    while k > 1 and j < k - 1:
        vals = [row[j] for row in grid if row[j].strip()]
        if len(vals) >= 2 and all(_SYMBOL_ONLY.match(v.strip()) for v in vals):
            for row in grid:
                row[j:j + 2] = [f"{row[j]} {row[j + 1]}".strip()]
            if names:
                names[j:j + 2] = [f"{names[j]} {names[j + 1]}".strip()]
            k -= 1
        else:
            j += 1
    return names, grid


# --------------------------------------------------------------------------- #
# admission gate -- is this region a table at all?
# --------------------------------------------------------------------------- #
# NOTE: _score_grid is a *grid selector*, not a table detector. Upstream marker
# knows a region is a table because its layout model said so; here nothing does,
# so prose must be rejected BEFORE scoring. Measured against synthetic samples:
# a paragraph re-split into OCR tokens still scores ~0.92, so score alone is
# useless as a gate. The signal that actually separates them is the size of the
# inter-token gap: table cells are separated by >= ~1 cell-height of whitespace,
# while words inside a sentence are separated by a fraction of a glyph height.
def row_token_gaps(rows):
    """All inter-token horizontal gaps across rows (next.x0 - prev.x1)."""
    gaps = []
    for spans, _y0, _y1 in rows:
        for a, b in _pairwise(spans):
            gaps.append(b[1] - a[2])
    return gaps


def median_row_height(rows) -> float:
    hs = sorted(y1 - y0 for _, y0, y1 in rows)
    return hs[len(hs) // 2] if hs else 10.0


def looks_like_table(rows, min_cols: int = 3, gap_ratio: float = 1.15) -> bool:
    """Cheap geometric admission test run BEFORE grid reconstruction.

    Requires:
      * >= MIN_TABLE_ROWS rows with >= MIN_CELLS_PER_ROW tokens,
      * >= ``min_cols`` columns (2-column regions are too often lists / TOC
        entries / side-by-side text -- they need an explicit page hint),
      * median inter-token gap >= ``gap_ratio`` x median row height (the real
        discriminator: cell separation vs. word spacing).
    """
    med_h = median_row_height(rows)
    rich = [r for r in rows if len(r[0]) >= MIN_CELLS_PER_ROW]
    if len(rich) < MIN_TABLE_ROWS:
        return False
    gaps = row_token_gaps(rows)
    if not gaps:
        return False
    gaps.sort()
    median_gap = gaps[len(gaps) // 2]
    if median_gap < gap_ratio * med_h:
        return False
    modal_k = Counter(len(r[0]) for r in rich).most_common(1)[0][0]
    return modal_k >= min_cols


# --------------------------------------------------------------------------- #
# public entry
# --------------------------------------------------------------------------- #
def recon_borderless_table(rows, min_score: float = 0.0):
    """Reconstruct a borderless table from grouped OCR rows.

    ``rows``: output of :func:`group_ocr_rows` -- ``[(spans, y0, y1)]`` with
    ``spans = [(text, x0, x1)]``.

    Returns ``(table_rows, score, meta)`` where ``table_rows`` is a rectangular
    ``List[List[str]]`` with the header as row 0, or ``(None, score, meta)``
    when no grid resolves or the score is below ``min_score``.

    ``meta`` carries diagnostics: ``k`` (columns), ``rows`` (data rows),
    ``grid`` (which candidate won), and ``purity_cols`` (how many columns have
    a dominant cell type) -- used by the caller to guard against promoting
    ordinary prose to a table.
    """
    meta = {"k": 0, "rows": 0, "grid": "", "purity_cols": 0}
    if not rows or not _garble_ok(rows):
        return None, 0.0, meta

    first_data_y = _find_header_band(rows)
    guessed_band = False
    if first_data_y is None:
        # No numeric transition to anchor the data region. Take the first
        # span-rich row as the data start, but do NOT treat the lines above it
        # as a header band: unlike marker we have no layout model telling us
        # that region belongs to the table, so those lines are body prose and
        # would be swallowed into the header row. The header is instead taken
        # from the first data row below.
        rich = [y0 for spans, y0, _ in rows if len(spans) >= MIN_CELLS_PER_ROW]
        if rich:
            first_data_y = min(rich)
            guessed_band = True

    if first_data_y is not None:
        data = [(spans, y0) for spans, y0, _ in rows
                if y0 >= first_data_y and len(spans) >= MIN_CELLS_PER_ROW]
        band = [] if guessed_band else [
            (spans, y0) for spans, y0, _ in rows if y0 < first_data_y]
        if guessed_band:
            n_hdr = None
        else:
            n_hdr = (len([1 for spans, _ in band for t, _x0, _x1 in spans]) or None)
    else:
        data = [(spans, y0) for spans, y0, _ in rows
                if len(spans) >= MIN_CELLS_PER_ROW]
        band, n_hdr = [], None

    data_rows = [spans for spans, _ in data]
    if len(data_rows) < MIN_TABLE_ROWS:
        return None, 0.0, meta

    # gap_min: upstream 2.5pt on ~10pt text == ~0.25 median row height.
    heights = sorted(y1 - y0 for _, y0, y1 in rows)
    med_h = heights[len(heights) // 2] or 10.0
    gap_min = max(2.0, 0.25 * med_h)
    avg_w = _grid_width(rows) / max(2, len(data_rows[0]))

    cands = _candidates(data_rows, gap_min)
    if not cands:
        return None, 0.0, meta
    name, best, score = _pick_winner(cands, n_hdr)
    if not best:
        return None, score, meta
    k, cut_xs, grid, counts = best
    avg_w = _grid_width(rows) / max(1, k)

    meta.update({"k": k, "rows": len(grid), "grid": name})

    if band:
        names, _n = _stitch_band_headers(band, cut_xs, k, avg_w)
        has_header = True
    else:
        names, has_header = [], False

    if len(grid) < MIN_TABLE_ROWS:
        return None, score, meta

    if first_data_y is not None:
        grid_y = list(zip(grid, [y0 for _, y0 in data[-len(grid):]]))
        _attach_wrapped_lines(rows, first_data_y, grid_y, cut_xs, avg_w)
        grid = [g for g, _ in grid_y]

    if not has_header and grid:
        names, grid, has_header = grid[0], grid[1:], True
        if len(grid) < 1:
            return None, score, meta

    names, grid = _merge_marker_columns(names, grid)

    # purity_cols: columns whose non-empty data cells are >=60% one type.
    purity_cols = 0
    kk = len(grid[0]) if grid else 0
    for j in range(kk):
        vals = [r[j] for r in grid if r[j].strip()]
        if len(vals) < 2:
            continue
        cc = Counter(_cell_class(v) for v in vals)
        cc.pop("empty", None)
        if cc and cc.most_common(1)[0][1] / sum(cc.values()) >= 0.6:
            purity_cols += 1
    meta["purity_cols"] = purity_cols

    if score < min_score:
        return None, score, meta

    out_rows = ([names] if has_header and any(n.strip() for n in names) else []) + grid
    return out_rows, score, meta
