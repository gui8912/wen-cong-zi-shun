# -*- coding: utf-8 -*-
"""扫描质量前置体检：先说清"这页本来就糊"，别让人以为是认字不行。

为什么要有这一层
----------------
OCR 的置信度只说"模型自己对不对有底"，不说"这页到底能不能认"。一张 150dpi
手机翻拍、左暗右亮的页面，模型会把每一行都标成 0.6，用户看到的是"几十处疑点"，
于是逐条核——核完发现原件上本来就虚，白花一上午。反过来，一页干净利落的扫描件
出两三处低置信，那才是真要看的。

这一层在认字**之前**量页面的物理条件，给每页一个结论：能认 / 勉强 / 别指望。
按两类分开说：
- 扫得不行（dpi 不够、虚、歪、有阴影、黑边、噪点、淡墨）→ 重扫比校对省事
- 本来就没字（空白页/分隔页）→ 不该算进疑点总量

只量不修。纠偏已有 deskew 管；这里不改像素，免得"体检"顺手把证据改了。

指标口径（都在灰度图上算，纯 cv2/numpy）
--------------------------------------
- dpi_eff  嵌入图的有效分辨率 = 图像像素宽 / 显示宽(inch)。矢量页为 0。
           这是硬上限：150dpi 的底图，后续渲染成 300 也不会长出新细节。
- contrast 纸底（网格 90 分位）与墨心（墨迹 5 分位）的灰度差。
- eta      Otsu 的类间方差占比（判别比）。双峰越清楚越接近 1；底灰重、墨淡时塌下来。
- edge_w   笔画边缘的过渡宽度（像素）≈ 对比度 / 边界梯度。清晰件 1.5~3px，
           虚焦/压缩过度会到 6px 以上。比"梯度大小"更少受对比度干扰。
- shadow   8×8 网格纸底亮度的极差。装订边压太近、顶灯偏一侧都会拉大。
- edge_dark 四边各 2% 带宽里的暗像素占比。扫描仪开盖漏光/书脊黑影都在这。
- noise    面积 ≤3px 的孤立连通域占全部连通域的比例（底灰被当成字的典型长相）。
- dull     墨迹 5 分位灰度，越大越淡（细笔画先断）。
- line_pt  正文行高的中位数（pt）。太小说明原件字就小，与 dpi 无关。
- skew     整页倾斜角（度），由 deskew 的同一套投影法给出，不带纠偏门槛。

分级只用"能落地"的几条，不做综合评分：一堆 0.7 加权出来的分数没人看得懂，
人只想知道"这页要不要重扫"。
"""
import os
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

import deskew
import orient

# 嵌入图有效分辨率：低于 bad 就是"再怎么认也认不出小字"，重扫才有用
DPI_BAD, DPI_WARN = 150, 200
# 笔画过渡宽度（像素，按 200dpi 算）：清晰件 2~3，虚焦 6+
EDGE_W_BAD, EDGE_W_WARN = 7.0, 4.5
# 纸底与墨心的灰度差
CONTRAST_BAD, CONTRAST_WARN = 55.0, 90.0
# Otsu 判别比
ETA_BAD, ETA_WARN = 0.55, 0.70
# 纸底亮度极差（阴影/明暗不均）
SHADOW_BAD, SHADOW_WARN = 110.0, 55.0
# 四边暗带占比（黑边/书脊影）
EDGE_BAD, EDGE_WARN = 0.12, 0.05
# 孤立噪点占比
NOISE_BAD, NOISE_WARN = 0.72, 0.55
# 墨心灰度（淡墨）
DULL_WARN = 135.0
# 行高（pt）：小五号约 9pt，六号 7.5pt，再小就是脚注/密排
LINE_BAD, LINE_WARN = 5.0, 6.8
# 倾斜角：超过 2° 就该提醒（自动纠偏能救，但表格判定会跟着抖）
SKEW_WARN = 2.0
# 墨迹占比低于此值当作"几乎没字"
INK_BLANK = 0.0008


def _tile_bg(gray: np.ndarray, n: int = 8) -> np.ndarray:
    """每格取高分位当该格纸底。用分位而不是均值：均值会被格子里的字拖低。"""
    h, w = gray.shape[:2]
    ys = np.linspace(0, h, n + 1).astype(int)
    xs = np.linspace(0, w, n + 1).astype(int)
    out = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            cell = gray[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            out[i, j] = np.percentile(cell, 90) if cell.size else 255.0
    return out


def _flatten(gray: np.ndarray) -> tuple:
    """平场校正：按每格纸底把亮度拉平，返回 (归一图, 纸底图, 纸底极差)。

    为什么必须做：一页右暗左亮时，全局 Otsu 会把暗侧整片判成墨迹（实测墨迹占比
    从 2.5% 涨到 44%），对比度、判别比、行高跟着全错——体检反而把"有阴影"报成
    "整页黑"。归一到局部纸底后，剩下的差异才是字与底的关系。
    黑边/书脊影不参与归一：那是真的黑，洗白了就漏检了，所以另用原图量。
    """
    h, w = gray.shape[:2]
    tiles = _tile_bg(gray)
    bg_map = cv2.resize(tiles, (w, h), interpolation=cv2.INTER_CUBIC)
    bg_map = np.maximum(bg_map, 8.0)
    norm = np.clip(gray.astype(np.float32) * (255.0 / bg_map), 0, 255)
    return norm.astype(np.uint8), bg_map, float(tiles.max() - tiles.min())


def measure(img_rgb: np.ndarray, dpi: float = 200.0) -> Dict:
    """量一页的物理条件。只读像素，不改图。"""
    if img_rgb is None or getattr(img_rgb, "size", 0) == 0:
        return {"level": "blank", "reasons": ["这页没有图像内容"]}
    gray = img_rgb if img_rgb.ndim == 2 else cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    px_per_pt = float(dpi) / 72.0

    flat, bg_map, shadow = _flatten(gray)
    bg = float(np.median(bg_map))

    # 空白页必须在 Otsu 之前判：一页接近纯色时 Otsu 会把其中一半判成"墨"，
    # 实测空白页墨迹占比算出 77%，然后被判成"墨色淡到快没了"——正好反了。
    dark_ratio = float((gray < (bg - 50)).mean())

    th, bw = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = bw > 0
    ink = float(mask.mean())

    m = {"ink": round(ink, 5), "bg": round(bg, 1), "thresh": round(float(th), 1),
         "dark_ratio": round(dark_ratio, 5)}
    # 阴影/黑边用原图：这两样就是要看"暗"，平场校正会把它们抹平
    dark = gray < (bg - 60)
    # 边带取页面最外 2%，但限制在 3~12 像素：小截图（几百像素宽）按 2% 取
    # 只有四五像素，正好切在内容边上，会把"截图有边框"报成"扫描仪漏光"。
    bh = max(3, min(int(h * 0.02), 12))
    bwid = max(3, min(int(w * 0.02), 12))
    # 太小的图、或长宽比不像文档页的不判边缘：一张 1004×431 的截图没有
    # "盖板漏光"这回事，按 2% 取边带只会切到截图自己的边框，报成扫描故障。
    doc_like = min(w, h) >= 600 and 0.5 <= (float(w) / max(h, 1)) <= 1.8
    if doc_like:
        edge_dark = float(max(dark[:bh, :].mean(), dark[-bh:, :].mean(),
                              dark[:, :bwid].mean(), dark[:, -bwid:].mean()))
    else:
        edge_dark = 0.0
    m["shadow"] = round(shadow, 1)
    m["edge_dark"] = round(edge_dark, 4)
    # 墨心暗度取墨迹内的低分位：全图分位会落在"字与白之间"，干净件也会报淡墨
    m["dull"] = (round(float(np.percentile(gray[mask], 5)), 1) if mask.any() else 0.0)

    if dark_ratio < INK_BLANK:
        m["ink"] = round(dark_ratio, 5)
        m.update({"contrast": 0.0, "eta": 0.0, "edge_w": 0.0, "noise": 0.0, "line_pt": 0.0})
        return m

    if ink < INK_BLANK:
        m.update({"contrast": 0.0, "eta": 0.0, "edge_w": 0.0, "noise": 0.0, "line_pt": 0.0})
        return m

    # 对比度、判别比、边缘、行高都在归一图上算：归一后剩下的差异才是笔画与底
    vals = flat[mask]
    ink_p5 = float(np.percentile(vals, 5))
    contrast = max(0.0, 255.0 - ink_p5)

    # Otsu 判别比：η = 类间方差 / 总方差
    var = float(flat.var())
    n0 = float((flat <= th).sum()) / flat.size
    if var > 1e-6 and 1e-6 < n0 < 1 - 1e-6:
        mu0 = float(flat[flat <= th].mean())
        mu1 = float(flat[flat > th].mean())
        eta = n0 * (1 - n0) * (mu1 - mu0) ** 2 / var
    else:
        eta = 0.0

    # 笔画边缘过渡宽度：边界带上的梯度均值（Sobel L1 近似），再用对比度归一
    gx = cv2.Sobel(flat, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(flat, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy) / 4.0          # 归一化到"每像素灰度差"
    k = np.ones((3, 3), np.uint8)
    band = cv2.dilate(mask.astype(np.uint8), k) > cv2.erode(mask.astype(np.uint8), k)
    edge_w = contrast / max(float(grad[band].mean()) if band.any() else 0.0, 0.5)

    # 孤立小连通域占比
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        noise = float((areas <= 3).sum()) / float(len(areas))
    else:
        noise = 0.0

    # 行高：水平投影里连续墨迹带的厚度
    # 打印行会被上下伸部/标点切成几段，所以取 70 分位而不是中位——中位拿到的是
    # 半截带（实测 12pt 字被报成 6.1pt，白白警告"字太小"）。
    rows = mask.sum(axis=1).astype(np.float32)
    line_px = 0.0
    if rows.size > 8:
        rows = cv2.GaussianBlur(rows.reshape(-1, 1), (1, 5), 0).ravel()
        hi = float(np.percentile(rows, 98))
        lo = float(np.percentile(rows, 30))
        on = rows > lo + 0.30 * max(hi - lo, 1.0)
        runs, cur = [], 0
        for v in on:
            if v:
                cur += 1
            elif cur:
                runs.append(cur)
                cur = 0
        if cur:
            runs.append(cur)
        runs = [r for r in runs if 3 <= r <= h * 0.12]
        if runs:
            line_px = float(np.percentile(runs, 70))
    line_pt = line_px / px_per_pt if line_px else 0.0

    try:
        sk, gain = deskew.estimate_skew_raw(gray)
    except Exception:
        sk, gain = 0.0, 1.0

    m.update({
        "contrast": round(contrast, 1),
        "eta": round(float(eta), 3),
        "edge_w": round(float(min(edge_w, 20.0)), 2),
        "noise": round(noise, 3),
        "line_pt": round(line_pt, 1),
        "skew": float(sk), "skew_gain": float(gain),
        "ink_p5": round(ink_p5, 1),
    })
    return m


def _fmt_pct(x: float) -> str:
    return "%.0f%%" % (x * 100)


def grade(m: Dict, dpi_eff: Optional[float] = None, vector: bool = False) -> Dict:
    """把指标翻成"这页能不能认"。返回 level / reasons / hints（可执行建议）。"""
    if m.get("level") == "blank" and not m.get("ink"):
        return {"level": "blank", "reasons": ["这页没有图像内容"], "hints": []}
    ink = float(m.get("ink") or 0.0)
    if ink < INK_BLANK:
        return {"level": "blank", "reasons": [
            "这页几乎没有字（墨迹 %.2f%%），可能是分隔页/背页" % (ink * 100)],
            "hints": ["空白页不必核，已从疑点总量里排除"]}

    reasons, hints, level = [], [], "ok"

    def worst(lv):
        nonlocal level
        order = {"ok": 0, "warn": 1, "bad": 2}
        if order[lv] > order[level]:
            level = lv

    if dpi_eff and not vector:
        if dpi_eff < DPI_BAD:
            worst("bad")
            reasons.append("底图只有 %.0fdpi（正文小字撑不住，认不准是它先不行）" % dpi_eff)
            hints.append("找原件按 300dpi 重扫这一页，比逐字校对快")
        elif dpi_eff < DPI_WARN:
            worst("warn")
            reasons.append("底图 %.0fdpi（低于 200），小字容易漏笔画" % dpi_eff)
            hints.append("有原件就重扫 300dpi")

    ew = float(m.get("edge_w") or 0.0)
    c = float(m.get("contrast") or 0.0)
    if c and c < CONTRAST_BAD:
        worst("bad")
        reasons.append("墨色淡到快没了（笔画只比纸底深 %.0f 级），细笔画多半已经断" % c)
        hints.append("原件发灰就重扫；电子版就换清楚的同一份")
    elif c and c < CONTRAST_WARN:
        worst("warn")
        reasons.append("墨色偏淡（比纸底深 %.0f 级），细笔画容易断" % c)
    et = float(m.get("eta") or 0.0)
    if c >= CONTRAST_WARN and et and et < ETA_WARN:
        worst("warn")
        reasons.append("纸底有杂灰（字与底分不干净，双峰只有 %.2f）" % et)
        hints.append("扫描时用「文字/黑白」模式，别用彩色灰度；底灰重的页重扫更省事")
    elif ew <= EDGE_W_WARN and float(m.get("dull") or 0) > DULL_WARN:
        # 字边已经报虚时不再叠"墨心淡"：同一个原因说两遍，人会以为有两处毛病
        worst("warn")
        reasons.append("墨心偏灰（最暗 %d/255），曝光偏高或墨色太淡" % int(m.get("dull") or 0))

    if ew > EDGE_W_BAD:
        worst("bad")
        reasons.append("笔画边缘发虚（过渡约 %.0f 像素），像翻拍或压缩过度" % ew)
        hints.append("这一页重扫；手机翻拍请用扫描模式、别开美颜/压缩")
    elif ew > EDGE_W_WARN:
        worst("warn")
        reasons.append("字边略虚（过渡约 %.0f 像素）" % ew)

    sh = float(m.get("shadow") or 0.0)
    if sh > SHADOW_BAD:
        worst("bad" if sh > SHADOW_BAD * 1.6 else "warn")
        reasons.append("页面明暗不均（纸底亮度差 %.0f），装订边或顶灯偏一侧" % sh)
        hints.append("重扫时压平书脊、避开侧光；靠暗侧的边栏字最易漏")
    elif sh > SHADOW_WARN:
        worst("warn")
        reasons.append("纸底有点不均（亮度差 %.0f）" % sh)

    ed = float(m.get("edge_dark") or 0.0)
    if ed > EDGE_BAD:
        worst("bad")
        reasons.append("边缘有黑带（占边带 %s），扫描仪盖板漏光/书脊影子" % _fmt_pct(ed))
        hints.append("重扫时把书压平、盖板贴实；黑带里的字基本救不回来")
    elif ed > EDGE_WARN:
        worst("warn")
        reasons.append("边缘有淡阴影（占边带 %s）" % _fmt_pct(ed))

    nz = float(m.get("noise") or 0.0)
    if nz > NOISE_BAD:
        worst("bad")
        reasons.append("散点多（%s 的墨点只有 1~3 像素），底灰被当成字了" % _fmt_pct(nz))
        hints.append("扫描时调高阈值/去底灰；这些点会变成零星错字")
    elif nz > NOISE_WARN:
        worst("warn")
        reasons.append("散点偏多（%s）" % _fmt_pct(nz))

    lp = float(m.get("line_pt") or 0.0)
    if lp and lp < LINE_BAD:
        worst("warn")
        reasons.append("行高只有 %.1fpt，原件字就小（约六号以下）" % lp)
    elif lp and lp < LINE_WARN:
        worst("warn")
        reasons.append("行高 %.1fpt 偏小，小字容易漏笔画" % lp)

    sk = abs(float(m.get("skew") or 0.0))
    if sk >= SKEW_WARN:
        worst("warn")
        reasons.append("整页歪 %.1f°（已自动摆正，再歪表格框线就对不上了）" % sk)
    elif sk >= 1.0:
        reasons.append("整页微斜 %.1f°（已自动摆正）" % sk)

    if not reasons:
        reasons.append("页面干净，认字没吃亏")
    return {"level": level, "reasons": reasons, "hints": hints}


def _page_dpi(doc, pno: int) -> tuple:
    """该页嵌入图的有效 dpi（取面积最大的那张），以及是否矢量页。"""
    try:
        page = doc[pno]
        infos = page.get_image_info() or []
    except Exception:
        return 0.0, False
    best_w, best_dpi = 0.0, 0.0
    for it in infos:
        try:
            bb = it.get("bbox") or (0, 0, 0, 0)
            wpt = float(bb[2]) - float(bb[0])
            hpt = float(bb[3]) - float(bb[1])
            if wpt <= 1 or hpt <= 1:
                continue
            px = float(it.get("width") or 0)
            py = float(it.get("height") or 0)
            if not px or not py:
                continue
            d = min(px / (wpt / 72.0), py / (hpt / 72.0))
            if wpt * hpt > best_w:
                best_w, best_dpi = wpt * hpt, d
        except Exception:
            continue
    vector = best_w <= 0
    return (0.0 if vector else round(best_dpi, 1)), vector


def check_pdf(pdf_path: str, dpi: int = 200, pages: Optional[Sequence[int]] = None,
              max_side: int = 2200, rots: Optional[Dict[str, int]] = None) -> Dict:
    """逐页体检。pages 为 1-based 页号列表，缺省全查。

    渲染 dpi 默认 200：量物理条件够用（指标都按 pt/归一化口径），
    比 300dpi 快一半；真到认字时才用 300，两件事互不影响。

    路径空/文件不在返回 {}，不返回"没有可体检的页面"这类空结论——
    `fitz.open(None)` 不报错，会给你一个 0 页空文档，一路走成"体检过了"。
    更糟的是调用方拿到这份空结论会把手上的好结论覆盖掉。

    rots：主流程对该页做过的整页摆正角（base.json 的 rots，页号 -> 90/180/270）。
    整页侧放的页必须先按同角度摆正再量，否则量到的是躺着的字（行高、边距全不对）。
    """
    if not pdf_path or not os.path.isfile(str(pdf_path)):
        return {}
    import fitz  # type: ignore
    out: List[Dict] = []
    with fitz.open(pdf_path) as doc:
        total = doc.page_count
        if total <= 0:
            return {}          # 0 页不是"干净"，是没得看
        want = sorted({int(p) for p in (pages or []) if 1 <= int(p) <= total}) or list(range(1, total + 1))
        for pno in want:
            page = doc[pno - 1]
            dpi_eff, vector = _page_dpi(doc, pno - 1)
            dw, dh = float(page.rect.width), float(page.rect.height)
            use = float(dpi)
            if max(dw, dh) / 72.0 * use > max_side:
                use = max(72.0, max_side / (max(dw, dh) / 72.0))
            try:
                pix = page.get_pixmap(matrix=fitz.Matrix(use / 72.0, use / 72.0), alpha=False)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                if pix.n == 1:
                    arr = np.repeat(arr, 3, axis=2)
                elif pix.n == 4:
                    arr = arr[:, :, :3]
            except Exception as e:
                out.append({"page": pno, "level": "warn", "size_pt": [round(dw, 1), round(dh, 1)],
                            "dpi_eff": dpi_eff, "vector": vector,
                            "reasons": ["渲染失败，没法量：%s" % e], "hints": []})
                continue
            rot = 0
            try:
                rot = int((rots or {}).get(str(pno)) or 0) % 360
            except (TypeError, ValueError):
                rot = 0
            if rot in (90, 180, 270):
                arr = orient.rotate_quarter(arr, rot)
            else:
                rot = 0
            m = measure(arr, dpi=use)
            g = grade(m, dpi_eff=dpi_eff, vector=vector)
            row = {"page": pno, "level": g["level"], "reasons": g["reasons"], "hints": g["hints"],
                   "size_pt": [round(dw, 1), round(dh, 1)],
                   "dpi_eff": dpi_eff, "vector": vector}
            if rot:
                row["rot"] = rot
            for k in ("ink", "contrast", "eta", "edge_w", "shadow", "edge_dark",
                      "noise", "dull", "line_pt", "skew", "bg"):
                if k in m:
                    row[k] = m[k]
            out.append(row)
    return {"pages": out, "summary": summarize(out)}


def summarize(rows: Sequence[Dict]) -> Dict:
    """整篇一句话：几页能认、几页别指望、要不要重扫。"""
    cnt = {"ok": 0, "warn": 0, "bad": 0, "blank": 0}
    bad_pages, warn_pages, blank_pages = [], [], []
    for r in rows:
        lv = r.get("level") or "ok"
        cnt[lv] = cnt.get(lv, 0) + 1
        if lv == "bad":
            bad_pages.append(r.get("page"))
        elif lv == "warn":
            warn_pages.append(r.get("page"))
        elif lv == "blank":
            blank_pages.append(r.get("page"))
    n = len(rows)
    if not n:
        advice = "没有可体检的页面"
    elif cnt["bad"]:
        advice = "第 %s 页扫描质量不行：先把%s重扫，再校对剩下的" % (
            _join(bad_pages), "这页" if len(bad_pages) == 1 else "这几页")
    elif cnt["warn"]:
        advice = "第 %s 页有点勉强，出错多从%s来" % (
            _join(warn_pages), "这页" if len(warn_pages) == 1 else "这几页")
    elif cnt["blank"] == n:
        advice = "整篇几乎没字，确认发对文件了吗"
    else:
        advice = "扫描质量没问题，疑点可以照常逐条核"
    if blank_pages:
        advice += "；第 %s 页是空白页，不必核" % _join(blank_pages)
    return {"total": n, "ok": cnt["ok"], "warn": cnt["warn"], "bad": cnt["bad"],
            "blank": cnt["blank"], "bad_pages": bad_pages, "warn_pages": warn_pages,
            "blank_pages": blank_pages, "advice": advice}


def _join(pages: Sequence[int], limit: int = 8) -> str:
    ps = [str(p) for p in pages if p]
    if len(ps) > limit:
        return "、".join(ps[:limit]) + " 等 %d 页" % len(ps)
    return "、".join(ps)


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description="扫描质量体检")
    ap.add_argument("pdf")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--pages", default="", help="1-based, e.g. 1,3-5")
    a = ap.parse_args()
    pgs = []
    for part in (a.pages or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            x, y = part.split("-", 1)
            pgs += list(range(int(x), int(y) + 1))
        else:
            pgs.append(int(part))
    res = check_pdf(a.pdf, dpi=a.dpi, pages=pgs or None)
    print(json.dumps(res, ensure_ascii=False, indent=2))
