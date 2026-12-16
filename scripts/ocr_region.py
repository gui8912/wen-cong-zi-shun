# -*- coding: utf-8 -*-
"""指定区域重识别（本地）：把框内单独裁出来，高 dpi 再识别一遍。

用途：工作台左栏「识别框」不准 / 漏行时，人工圈一个框，只对框内内容重新识别，
      不必整页重跑。坐标一律是 canonical 300dpi 像素（与 base.json 的 box 同一套），
      页面若纠过偏，按同一角度摆正后再裁，和左栏预览图看到的完全对齐。

全程本地：只调用 PP-OCRv6 权重，不上传任何图片（硬规则）。

用法（一次性）：
  python ocr_region.py PDF --page 1 --boxes "50,60,283,88|300,60,700,88" [--dpi 420]
用法（常驻，工作台用）：
  python ocr_region.py --serve      # 每行一个请求 JSON，回一行结果 JSON
  请求：{"pdf":"...","page":1,"dpi":420,"skew":0,"boxes":[[x0,y0,x1,y1],...]}
输出：
  {"ok":true,"page":1,"dpi":420,"items":[{"box":[..],"text":"..","paras":["..",".."],
    "score":0.99,"lines":[{"text":"..","score":..,"box":[..]}]}]}

段落：框里识别出的行会用整页转换同一套断行规则（行距/缩进/行末标点/右边界）
重新聚成段落，paras 就是这些段，text 是它们首尾相接的全文（兼容老调用方）。
只拼行不聚段的话，一个框圈住三段的区域会被挤成一整段，段落结构就没了。
"""
import argparse
import contextlib
import json
import os
import sys
import time

import numpy as np

# 常驻模式下 stdout 是"协议通道"，父进程一行一行读结果；模块导入期任何一句
# print（pymupdf 的弃用警告就爱往 stdout 写）都会被当成结果行解析失败。
# 所以一进来就把 stdout 改道到 stderr，结果行只走真正的那根管子。
_REAL_OUT = sys.stdout
if "--serve" in sys.argv:
    sys.stdout = sys.stderr

ENGINE_DIR = os.environ.get("PDF2WORD_ENGINE_DIR", "")
if ENGINE_DIR and os.path.isdir(ENGINE_DIR) and ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pdf_to_word import (CANON_DPI, Line, _as_list, _drop_header_footer, _render,
                         _xycut_columns, build_ocr, lines_to_paragraphs)  # noqa: E402
import deskew  # noqa: E402
import orient  # noqa: E402

_OCR = None


def _engine():
    """引擎只建一次：模型加载 2s+，常驻进程里重复建等于每点一次按钮都等两秒。"""
    global _OCR
    if _OCR is None:
        _OCR = build_ocr(medium=True)
    return _OCR


def _gray_debackground(img: np.ndarray) -> np.ndarray:
    """灰度 + 去底色（大尺度闭运算估背景后除法归一化）。"""
    try:
        import cv2
    except Exception:
        return img
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    return cv2.cvtColor(norm, cv2.COLOR_GRAY2RGB)


def _enhance(crop: np.ndarray, min_h: int = 96):
    """小框放大后再识别：一行字只有几十像素高时 PP-OCR 很容易断字。返回 (图, 放大倍数)。"""
    try:
        import cv2
    except Exception:
        return crop, 1.0
    h = crop.shape[0]
    if h and h < min_h:
        k = min(4.0, max(1.0, min_h / float(h)))
        return cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC), k
    return crop, 1.0


def _parse_boxes(s):
    """接受 "x0,y0,x1,y1|x0,..." 字符串或 [[...],[...]] 列表。"""
    if isinstance(s, (list, tuple)):
        raw = [list(map(float, b)) for b in s]
    else:
        raw = []
        for chunk in (s or "").replace(";", "|").split("|"):
            chunk = chunk.strip()
            if not chunk:
                continue
            parts = [p for p in chunk.replace(" ", ",").split(",") if p != ""]
            if len(parts) != 4:
                raise ValueError(f"bad box {chunk!r}, expect x0,y0,x1,y1")
            raw.append([float(p) for p in parts])
    out = []
    for x0, y0, x1, y1 in raw:
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        out.append([x0, y0, x1, y1])
    return out


def _sort_lines(items):
    """按视觉顺序（先行后列）排：一个框里选到多行时不至于颠倒。"""
    if not items:
        return items
    hs = sorted((it["box"][3] - it["box"][1]) for it in items)
    tol = max(8.0, hs[len(hs) // 2] * 0.6)
    return sorted(items, key=lambda it: (round(it["box"][1] / tol), it["box"][0]))


def _as_lines(items):
    """识别出的行 -> Line，交给整页同一套聚段规则用。"""
    out = []
    for it in items:
        x0, y0, x1, y1 = it["box"]
        out.append(Line(page=1, text=it["text"], x0=x0, y0=y0, x1=x1, y1=y1,
                        score=it.get("score") or 0.0))
    return out


def _paras_of(items, box=None, page_size=None, drop_boxes=None):
    """框里的行按段落切开，返回段落文本列表。

    以前这里只是 "".join(所有行)：框圈住含几段的区域时，出来的是一长条
    没有段落边界的文字，写进右栏等于把排版毁了。这里复用整页转换的
    lines_to_paragraphs（行距众数 + 缩进 + 行末标点 + 右边界参差度），
    框内成段的口径与整页直出完全一致。
    """
    lns = _as_lines(items)
    if not lns:
        return []
    med = float(np.median([ln.y1 - ln.y0 for ln in lns])) or 20.0
    # 框几乎盖住整页时，它等价于"整页重来"：页眉页脚按整页那套规矩剔掉，
    # 否则 wipe 模式下页眉会被并进第一段，成稿和整页直出的结果对不上。
    if box and page_size and _covers_page(box, *page_size):
        if drop_boxes:
            # 底稿已经判过哪些行是页眉页脚，重来不该判出第二套结论
            lns = [ln for ln in lns if not _near_any(ln, drop_boxes)]
        _drop_header_footer(lns, float(page_size[1]))
        lns = [ln for ln in lns if not ln.drop]
    if box and len(lns) >= 10:
        # 框横跨双栏时先切栏，否则左右栏会按 y 交错读成一句话
        _xycut_columns(lns, max(1.0, box[2] - box[0]), max(1.0, box[3] - box[1]))
    return [b.text for b in lines_to_paragraphs(lns, med) if (b.text or "").strip()]


def _near_any(ln, boxes, pad: float = 6.0) -> bool:
    """这一行的中心是否落在某个给定框里（用中心点判定，抗框边抖动）。"""
    cx = (ln.x0 + ln.x1) / 2.0
    cy = (ln.y0 + ln.y1) / 2.0
    for b in boxes:
        if b[0] - pad <= cx <= b[2] + pad and b[1] - pad <= cy <= b[3] + pad:
            return True
    return False


def _covers_page(box, page_w, page_h) -> bool:
    """框是不是（基本）盖住了整页：只在这时套用页眉页脚的全局判定。"""
    try:
        pw, ph = float(page_w), float(page_h)
    except (TypeError, ValueError):
        return False
    if pw <= 0 or ph <= 0:
        return False
    return (box[2] - box[0]) >= pw * 0.6 and (box[3] - box[1]) >= ph * 0.6


def run(pdf, page, boxes, dpi=420, skew=0.0, pad=6.0, prep="gray", drop_boxes=None,
        rot=0):
    """识别若干框，返回 {ok, page, dpi, items:[...]}（坐标为 canonical 300dpi）。

    rot 是主流程对该页做过的整页摆正角（90/180/270，见 orient.py），必须与 skew
    同序合成：先顺时针转 rot，再按 skew 微调——和 OCR 时看到的像素保持同一坐标系。
    """
    import fitz

    pdf = os.path.abspath(pdf)
    if not os.path.isfile(pdf):
        return {"ok": False, "error": f"文件不存在: {pdf}"}
    bx = _parse_boxes(boxes)
    if not bx:
        return {"ok": False, "error": "没有给框"}
    t0 = time.time()
    with fitz.open(pdf) as doc:
        if page < 1 or page > doc.page_count:
            return {"ok": False, "error": f"页码越界 1..{doc.page_count}"}
        img = _render(doc[page - 1], dpi=dpi)
    if rot:
        img = orient.rotate_quarter(img, int(rot))
    if skew:
        img = deskew.rotate_keep_size(img, skew)
    ih, iw = img.shape[:2]
    ocr = _engine()   # 引擎放到最后建：页码/文件不对时不该先花两秒加载模型

    sc = float(dpi) / float(CANON_DPI or 300)
    padp = float(pad) * sc
    items = []
    for box in bx:
        x0 = max(0, int(round(box[0] * sc - padp)))
        y0 = max(0, int(round(box[1] * sc - padp)))
        x1 = min(iw, int(round(box[2] * sc + padp)))
        y1 = min(ih, int(round(box[3] * sc + padp)))
        if x1 - x0 < 6 or y1 - y0 < 6:
            items.append({"box": box, "text": "", "paras": [], "score": 0.0, "lines": [],
                          "error": "框太小"})
            continue
        crop, k = _enhance(img[y0:y1, x0:x1])
        feed = _gray_debackground(crop) if prep == "gray" else crop

        res = ocr(feed)
        rboxes = _as_list(getattr(res, "boxes", None))
        txts = _as_list(getattr(res, "txts", None))
        scores = _as_list(getattr(res, "scores", None))
        # 每行坐标要除回 放大倍数×dpi 系数，才能还原到全页 canonical 空间
        back = sc * (k or 1.0)
        lines = []
        for li, (b, txt) in enumerate(zip(rboxes, txts)):
            t = str(txt).strip()
            if not t:
                continue
            xs = [p[0] for p in b]
            ys = [p[1] for p in b]
            lines.append({
                "text": t,
                "score": round(float(scores[li]), 4) if li < len(scores) else 0.0,
                "box": [round(box[0] + min(xs) / back, 1), round(box[1] + min(ys) / back, 1),
                        round(box[0] + max(xs) / back, 1), round(box[1] + max(ys) / back, 1)],
            })
        lines = _sort_lines(lines)
        # 段落：框里可能跨好几段，必须按版式切开。text 保留"全文"口径给老调用方。
        paras = _paras_of(lines, box, page_size=(iw / sc, ih / sc),
                           drop_boxes=drop_boxes)
        text = "".join(paras) if paras else "".join(l["text"] for l in lines)
        score = round(min([l["score"] for l in lines]), 4) if lines else 0.0
        items.append({"box": box, "text": text, "paras": paras, "score": score,
                      "lines": lines})

    return {"ok": True, "page": page, "dpi": dpi,
            "elapsed": round(time.time() - t0, 2), "items": items}


def serve():
    """常驻模式：stdin 每行一个请求，stdout 回一行 JSON。引擎常驻，重复框选不用重载模型。

    stdout 只准出结果行：引擎/依赖的日志一律转到 stderr，否则父进程 readline 会读到脏行。
    """
    with contextlib.redirect_stdout(sys.stderr):
        try:
            _engine()
        except Exception as e:
            print(f"[ocr_region] engine init failed: {e}", file=sys.stderr)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as e:
            print(json.dumps({"ok": False, "error": f"bad json: {e}"}, ensure_ascii=False),
                  file=_REAL_OUT, flush=True)
            continue
        try:
            with contextlib.redirect_stdout(sys.stderr):
                out = run(req.get("pdf") or "", int(req.get("page") or 0),
                          req.get("boxes") or [], dpi=int(req.get("dpi") or 420),
                          skew=float(req.get("skew") or 0.0), pad=float(req.get("pad") or 6.0),
                          prep=req.get("prep") or "gray", rot=int(req.get("rot") or 0),
                          drop_boxes=req.get("drop_boxes") or None)
        except Exception as e:
            out = {"ok": False, "error": str(e)}
        print(json.dumps(out, ensure_ascii=False), file=_REAL_OUT, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="OCR a page region only (local engine)")
    ap.add_argument("pdf", nargs="?", default="")
    ap.add_argument("--page", type=int, default=0, help="1-based page number")
    ap.add_argument("--boxes", default="", help="x0,y0,x1,y1[|x0,y0,...] in canonical 300dpi px")
    ap.add_argument("--dpi", type=int, default=420, help="render dpi for the crop (default 420)")
    ap.add_argument("--skew", type=float, default=0.0, help="deskew angle already applied to page")
    ap.add_argument("--rot", type=int, default=0, help="page orientation applied (90/180/270 cw)")
    ap.add_argument("--pad", type=float, default=6.0, help="padding in canonical px")
    ap.add_argument("--prep", choices=["gray", "none"], default="gray")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--serve", action="store_true", help="常驻模式：stdin/stdout 每行一 JSON")
    args = ap.parse_args(argv)

    if args.serve:
        serve()
        return 0

    if not args.pdf or not args.page or not args.boxes:
        print("ERROR: need PDF, --page and --boxes (or --serve)")
        return 2
    out = run(args.pdf, args.page, args.boxes, dpi=args.dpi, skew=args.skew,
              pad=args.pad, prep=args.prep, rot=args.rot)
    if not out.get("ok"):
        print(f"ERROR: {out.get('error')}")
        return 2
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
