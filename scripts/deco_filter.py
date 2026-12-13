# -*- coding: utf-8 -*-
"""装饰层过滤：斜向水印、浅灰底纹、红色印章。

为什么有这个：药监备案表那类真实件上压着两样"不是正文"的东西——

1. 满页斜向水印（本例是 YJQX，300dpi 下箭头状重复排布）。OCR 一定把它当字读，
   而且读出来的东西五花八门（GXFD / GXDA / XFD / 欢FEDA …），一个字都对不上，
   逐行校验时全部变成"孤立短段/低置信行"，把真问题埋掉。
2. 红色公章（本例是玉林市市场监督管理局）。环形文字按圈排，每个字都是斜的，
   OCR 读成 GENNDZ玉 / 督 / 同 这类残字。

两条判据都只依赖"渲染出来的这张图"，不认模板、不认具体文件，换一份件照样能用：

- 角度：真正文行是水平的（与全页中位角差 < 8°）。水印斜 45°，Δ≈45°。
  竖排文字会差 ~90°，所以只拦 8°..60° 这个区间，不碰竖排。
- 墨色：水印是浅灰（灰阶 210+），正文墨是深灰（本例 13~80）。
  全页墨色本来就淡的扫描件（中位墨灰 > 140）不启用这条，免得把淡字全删了。

公章另外在图像层面处理：红色像素的连通域里，够大且近似方形/圆形的判为印章，
把这些红色像素涂白再送 OCR（只涂红，压在上面的黑字不动）。红头文件的红色标题
是"一排字"，单字小、整行极扁，落不进这条判据。

剔除的记录不静默吞掉：返回的 stats 会带条数与样例，落进 base.json / 自检报告。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# 判据阈值（都做过实测标定，见 README「装饰层」一节）
SKEW_TOL = 8.0          # 与全页中位角的差超过这个度数 -> 斜排装饰
SKEW_MAX = 60.0         # 超过这个度数视为竖排正文，不拦
PALE_GRAY = 170.0       # 墨色灰阶高于此值 -> 浅色底纹/水印
PALE_GUARD = 140.0      # 全页中位墨灰高于此值（整页都淡）-> 关闭浅色判据
SEAL_SAT = 0.35         # 饱和度高于此值 -> 彩色墨（印章）
SEAL_ANGLE = 6.0        # 彩色墨且角度不对齐 -> 印章环形字
SEAL_SCORE = 0.85       # 彩色墨且置信度低 -> 印章环形字

# 图像层涂白红章：默认关闭。实测公章里除了环形乱码，还有一条水平、清晰、
# 正是"备案日期"取值的红字——涂白会连带删掉真数据。环形字交给上面的角度/置信度
# 判据处理，既干净又不丢字。
WHITEN_STAMPS = False

STAMP_MIN_FRAC = 0.055  # 印章边长下限（占页面短边比例）
STAMP_ASPECT = (0.45, 3.0)


# --------------------------------------------------------------------------- geometry


def _quad_pts(quad) -> List[Tuple[float, float]]:
    pts = []
    for p in quad:
        try:
            pts.append((float(p[0]), float(p[1])))
        except (TypeError, IndexError, ValueError):
            return []
    return pts


def quad_box(quad) -> Tuple[float, float, float, float]:
    pts = _quad_pts(quad)
    if not pts:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


def quad_angle(quad) -> float:
    """基线角度（度）。水平正文 ≈ 0，左上到右下斜排为负。"""
    pts = _quad_pts(quad)
    if len(pts) < 2:
        return 0.0
    (x0, y0), (x1, y1) = pts[0], pts[1]
    return math.degrees(math.atan2(y1 - y0, x1 - x0))


# --------------------------------------------------------------------------- ink


def ink_profile(img: np.ndarray, quad) -> Optional[Dict[str, float]]:
    """框内墨色的灰阶与饱和度（只看最深的那一层像素，不看整框平均）。"""
    x0, y0, x1, y1 = quad_box(quad)
    h, w = img.shape[:2]
    ix0 = max(0, int(x0)); ix1 = min(w, int(x1))
    iy0 = max(0, int(y0)); iy1 = min(h, int(y1))
    if ix1 - ix0 < 2 or iy1 - iy0 < 2:
        return None
    crop = img[iy0:iy1, ix0:ix1].astype(np.float32)
    gray = crop.mean(axis=2)
    # 墨色取"笔画芯"的灰阶。这里不能直接取全框 15 分位：**笔画稀疏的短行**
    # （落款日期、`02`、页码）墨点占比可能不到 15%，15 分位会落回白纸（255），
    # 于是被当成"浅灰底纹"整行删掉（实测落款日期 2026年12月13日 就被误删）。
    # 先挑出比纸面暗的像素：够多说明有真笔画，取其中较深的一档；一个都没有
    # （真正的水印/底纹是均匀浅灰，没有"深芯"）才退回全框分位。
    paper_dark = gray[gray < 200.0]
    if paper_dark.size >= 12:
        gval = float(np.percentile(paper_dark, 25))
    else:
        gval = float(np.percentile(gray, 15))
    dark = gray <= max(gval + 8.0, 1.0)
    if int(dark.sum()) < 12:
        return None
    px = crop[dark]
    mx = float(px.max(axis=1).mean())
    mn = float(px.min(axis=1).mean())
    sat = (mx - mn) / max(1.0, mx)
    return {"gray": float(gray[dark].mean()), "sat": sat}


def _page_profile(items: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
    """全页中位角（当作纸张倾斜）与中位墨灰（当作正文墨色）。"""
    angles = [it["angle"] for it in items if abs(it["angle"]) <= 12.0]
    skew = float(np.median(angles)) if angles else 0.0
    grays = [it["ink"]["gray"] for it in items
             if it.get("ink") and it["ink"].get("sat", 1.0) < 0.25]
    g0 = float(np.median(grays)) if grays else 90.0
    return skew, g0


def annotate(items: Sequence[Dict[str, Any]], img: np.ndarray) -> List[Dict[str, Any]]:
    """给每条 OCR 结果补上角度与墨色（缺的补 None，不报错）。"""
    out = []
    for it in items:
        d = dict(it)
        quad = d.get("quad")
        d["angle"] = quad_angle(quad) if quad is not None else 0.0
        d["ink"] = ink_profile(img, quad) if quad is not None else None
        d["box"] = quad_box(quad) if quad is not None else (0.0, 0.0, 0.0, 0.0)
        out.append(d)
    return out


# --------------------------------------------------------------------------- red stamp


def whiten_red_stamps(img: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """把红色印章的像素涂白，返回（新图, 印章区域列表）。

    只涂红色像素并向外扩 2px（吃掉抗锯齿边缘），压在章上的黑字保持不变。
    """
    try:
        import cv2
    except ImportError:
        return img, []
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # 红/朱红：色相贴 0（含绕回的高段），够艳且不是暗到看不见
    red = (((hue <= 18) | (hue >= 162)) & (sat >= 70) & (val >= 55)).astype(np.uint8)
    if red.sum() < 200:
        return img, []
    near = cv2.dilate(red, np.ones((5, 5), np.uint8), iterations=1)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
    if n <= 1:
        return img, []
    short = min(h, w)
    min_side = max(90, int(short * STAMP_MIN_FRAC))
    mask = np.zeros((h, w), np.uint8)
    found: List[Dict[str, Any]] = []
    for i in range(1, n):
        x, y, cw, ch, area = (int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]),
                              int(stats[i, 3]), int(stats[i, 4]))
        if cw < min_side or ch < min_side:
            continue                      # 单个红字/红头标题的一个字
        ar = cw / max(1.0, float(ch))
        if not (STAMP_ASPECT[0] <= ar <= STAMP_ASPECT[1]):
            continue                      # 细长红条（红头文件横排标题）
        fill = area / max(1.0, float(cw * ch))
        if fill < 0.06:
            continue                      # 太空（零星红点被连成一片）
        sub = red[y:y + ch, x:x + cw]
        if int(sub.sum()) < 300:
            continue
        mask[y:y + ch, x:x + cw] |= red[y:y + ch, x:x + cw]
        found.append({"box": [x, y, x + cw, y + ch], "area": int(sub.sum()),
                      "fill": round(fill, 3)})
    if not found:
        return img, []
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
    out = img.copy()
    out[mask > 0] = 255
    return out, found


# --------------------------------------------------------------------------- filter


# why -> kind：前端按 kind 着色，用户一眼看出剔的是水印还是印章。
# rot（斜排）与 pale（浅灰）都归 watermark；seal 归 seal；底纹单独标 shading。
_KIND_OF = {"rot": "watermark", "pale": "shading", "seal": "seal"}


def filter_items(items: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """按装饰层判据剔除；items 必须已经过 annotate()。

    stats 里两类计数并存：
      - rot/pale/seal：判据维度（兼容旧报告）
      - kinds：业务分类 watermark/shading/seal（前端着色用）
      - removed：逐条被剔记录（text/kind/why/box/angle/gray/sat），
        落进 base.json 供逐页对照——丢字必须留痕，且要能看出丢的是哪一类。
    """
    if not items:
        return [], {"rot": 0, "pale": 0, "seal": 0, "kinds": {},
                    "removed": [], "examples": []}
    skew, g0 = _page_profile(items)
    pale_on = g0 <= PALE_GUARD
    kept: List[Dict[str, Any]] = []
    stats = {"rot": 0, "pale": 0, "seal": 0, "kinds": {}, "removed": [],
             "skew": round(skew, 2), "ink_gray": round(g0, 1), "examples": []}
    for it in items:
        ang = abs(it.get("angle", 0.0) - skew)
        ink = it.get("ink") or {}
        gray = ink.get("gray")
        sat = ink.get("sat", 0.0)
        why = ""
        if SKEW_TOL <= ang <= SKEW_MAX:
            why = "rot"                     # 斜排：水印/装饰
        elif pale_on and gray is not None and gray >= PALE_GRAY:
            why = "pale"                    # 浅灰：底纹/水印
        elif sat >= SEAL_SAT and (ang >= SEAL_ANGLE or it.get("score", 1.0) < SEAL_SCORE):
            why = "seal"                    # 红章环形残字
        if why:
            kind = _KIND_OF[why]
            stats[why] += 1
            stats["kinds"][kind] = stats["kinds"].get(kind, 0) + 1
            rec = {"text": str(it.get("text", ""))[:40], "kind": kind, "why": why,
                   "box": [round(float(v), 1) for v in (it.get("box") or (0, 0, 0, 0))],
                   "angle": round(it.get("angle", 0.0), 1),
                   "gray": None if gray is None else round(gray, 0),
                   "sat": round(sat, 2)}
            stats["removed"].append(rec)
            if len(stats["examples"]) < 8:
                stats["examples"].append({"text": rec["text"], "why": why,
                                          "kind": kind, "angle": rec["angle"],
                                          "gray": rec["gray"], "sat": rec["sat"]})
            continue
        kept.append(it)
    return kept, stats
