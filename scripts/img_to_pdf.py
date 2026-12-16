# -*- coding: utf-8 -*-
"""把一张或多张图片合成 PDF（给"Ctrl+V 粘贴截图"用）。

为什么单独成脚本而不是塞进服务台：服务台的 HTTP 层保持纯标准库，
需要 pymupdf 的活统一交给转换解释器跑子进程，和页数探测同一套路。

用法：
    python img_to_pdf.py OUT.pdf IMG1 [IMG2 ...]

排版：**每页尺寸 = 图片原始像素按 300DPI 折算的物理尺寸，不缩放、无边距**。
这样后面 OCR 按 300DPI 渲染时正好还原成原始像素，不长不短——截图被放大
只会更糊，被缩小则会丢小字，都没有好处。多张图各占一页，顺序即参数顺序。
透明 PNG 先铺满白底，否则 alpha 区在部分阅读器里会渲染成黑块。

手机拍的照片先按 EXIF 方向摆正（exif_transpose）：手机竖着拍的照片，像素往往
是横着存的，只靠 EXIF 的 Orientation 标记提示看图软件转。不摆正就贴进 PDF，
纸面朝向先错一次——后面整页方向探测会把它转回来，文字读得对，但页面尺寸
（宽高）和用户看到的方向仍是错的。在入口就摆正，后面整条链路拿到的才是
"人眼看到的那张图"。读不到 EXIF / 出了岔子一律按原样贴，不挡转换。
"""
import os
import shutil
import sys
import tempfile

import fitz  # PyMuPDF

CANON_DPI = 300.0
MIN_SIDE = 72.0        # 1 英寸：极端小图（图标级）给个下限，免得页面小到取不到图


def _exif_upright(img_path: str, out_png: str) -> str:
    """按 EXIF 方向摆正并存成 PNG；本来就是正的 / 读不了 EXIF 时返回 ""（用原图）。"""
    try:
        from PIL import Image, ImageOps
    except Exception:
        return ""
    try:
        with Image.open(img_path) as im:
            orient = im.getexif().get(0x0112, 1)
            if orient in (None, 1):
                return ""
            fixed = ImageOps.exif_transpose(im).convert("RGB")
        fixed.save(out_png)
        return out_png
    except Exception:
        return ""


def _page_size(img_path: str):
    """图片像素 -> 页面 pt（按 300DPI 折算）；读不出尺寸时退回 A4。"""
    try:
        pix = fitz.Pixmap(img_path)
        w, h = float(pix.width), float(pix.height)
        pix = None
    except Exception:
        return 595.0, 842.0
    if w <= 0 or h <= 0:
        return 595.0, 842.0
    return max(MIN_SIDE, w / CANON_DPI * 72.0), max(MIN_SIDE, h / CANON_DPI * 72.0)


def build(out_pdf: str, images: list) -> int:
    doc = fitz.open()
    placed = 0
    tmpdir = tempfile.mkdtemp(prefix="p2w_img_")
    try:
        for i, src in enumerate(images):
            if not os.path.isfile(src):
                print(f"WARN: 跳过不存在的图片 {src}", flush=True)
                continue
            use = _exif_upright(src, os.path.join(tmpdir, f"{i}.png")) or src
            w, h = _page_size(use)
            page = doc.new_page(width=w, height=h)
            page.draw_rect(page.rect, color=None, fill=(1, 1, 1))   # 白底，垫住 alpha
            try:
                page.insert_image(page.rect, filename=use, keep_proportion=False)
            except Exception as e:
                print(f"WARN: 贴图失败 {src}: {e}", flush=True)
                doc.delete_page(page.number)
                continue
            placed += 1
    finally:
        shutil.rmtree(tmpdir, True)
    if placed == 0:
        doc.close()
        print("ERROR: 没有可用的图片", flush=True)
        return 2
    parent = os.path.dirname(os.path.abspath(out_pdf))
    if parent:
        os.makedirs(parent, exist_ok=True)
    doc.save(out_pdf)
    doc.close()
    print(f"OK -> {out_pdf} pages={placed}", flush=True)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print("usage: python img_to_pdf.py OUT.pdf IMG1 [IMG2 ...]")
        return 2
    return build(argv[0], argv[1:])


if __name__ == "__main__":
    sys.exit(main())
