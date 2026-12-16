# -*- coding: utf-8 -*-
"""整页方向校正（orient）：把整页转了 90/180/270 度的扫描件摆正。

为什么单独做一个模块
--------------------
deskew 只处理 ±6° 的微斜。整页侧放（90/270）或倒置（180）的页，投影法无从下手，
送进 OCR 会读出一串乱码——更糟的是"字都读出来了"的假象让人以为没事。
思路借鉴 Snap2Excel-PP（src/orientation.h），阈值按本机 PP-OCRv6 实测重定：

  1. 只跑文本检测（use_det=True, use_cls=False, use_rec=False），拿框 + 检测分；
     框的长宽比分布先分大方向：
       - 竖框占多数（vFrac>=0.65 且 hFrac<=0.30）：整页侧放（试 90/270），
         或真是竖排行文——两者光看框分不出，交给第 3 步试读分胜负；
       - 横框占多数（hFrac>=0.60）：只可能正立或倒置（试 180）；
       - 其余（表格、图文混排、框太少）：不判。宁可不动，不可瞎转。
  2. 原方向先试读几个框，得基线置信度 base。
  3. 候选方向（90/270 或 180）同样试读：只跑识别（use_det=False, use_rec=True），
     框沿用检测结果按方向换算后裁剪。
  4. 提交条件（全部成立才转）：best >= base+COMMIT_MARGIN 且 best >= base*COMMIT_RATIO
     且 best >= MIN_CAND_CONF。正立页 base≈0.99、候选方向只有 0.2~0.4（实测），
     达不到增益门槛不转；倒置/侧放页 base 掉到 0.4 上下，转正后回到 0.95+ 才转。

为什么检测分不能替代试读
------------------------
实测本机模型对倒置页的检测分几乎不变（0.743 vs 0.734），
Snap2Excel 靠 meanDb 快路判 180 的做法在 PP-OCRv6 上不成立——必须真读几个框。
单页额外开销约 0.5~0.9s（检测 0.35s + 试读 0.15~0.3s），换来整页不读成乱码。

坐标约定
--------
rot 是"把图按顺时针转多少度能摆正"，取值 0/90/180/270。
转 90/270 后图像宽高交换，整套坐标（行框/表框/预览/叠加层/框选重识别）都跟着
转到新坐标系，所以 map_box / unmap_box 成对提供：改动页面方向的地方必须同步
改坐标系，不能各转各的。
"""
import numpy as np

LONG_EDGE = 900          # 探测缩图长边（900 与 1600 的框分布一致，代价约 1/3）
MIN_BOXES = 4            # 框少于这个数不判：空白页、纯图页
ASPECT = 1.25            # 宽高比超过它才算"横框/竖框"
H_FRAC_MIN = 0.60        # 横框占比 >= 此值：按横排页处理（只试 180）
V_FRAC_MIN = 0.65        # 竖框占比 >= 此值 且 横框 <= V_HFRAC_MAX：按侧放页处理（试 90/270）
V_HFRAC_MAX = 0.30
SAMPLE = 6               # 每个方向试读几个框（取检测分最高的）
COMMIT_MARGIN = 0.12     # 候选必须高出基线的绝对置信度
COMMIT_RATIO = 1.5       # 且至少是基线的 1.5 倍
MIN_CAND_CONF = 0.80     # 候选方向平均置信度下限：都不像字就别转
CROP_PAD_FRAC = 0.15     # 裁剪外扩（相对框短边），防止贴边切掉笔画

_MODES_OFF = ("off", "0", "no", "none", "false")


def _as_list(v):
    """把 numpy 数组 / tuple / None 统一成 list（不依赖真值判断）。"""
    if v is None:
        return []
    if isinstance(v, np.ndarray):
        return v.tolist()
    return list(v)


_SWITCHES = ("use_det", "use_cls", "use_rec")


def _call(ocr, img, **kw):
    """调引擎探方向，调用前后把 use_det/use_cls/use_rec 原样恢复。

    RapidOCR.__call__ 会把这三个开关写回引擎实例（update_params 只跳过 None）：
    一次"只检测"的调用就把共享引擎永久改成只检测，之后整页 OCR 只回检测框、
    一行文字都没有，而且不报任何错。方向探测借的是同一个引擎，必须自己收拾干净。
    """
    saved = {k: getattr(ocr, k, None) for k in _SWITCHES}
    try:
        return ocr(img, **kw)
    finally:
        for k, v in saved.items():
            if v is not None:
                try:
                    setattr(ocr, k, v)
                except Exception:
                    pass


def rotate_quarter(img, rot):
    """把图顺时针转 rot 度（0/90/180/270），返回连续内存的新数组。"""
    try:
        rot = int(rot or 0) % 360
    except (TypeError, ValueError):
        return img
    k = {90: 3, 180: 2, 270: 1}.get(rot, 0)   # np.rot90 的正 k 是逆时针
    if not k:
        return img
    return np.ascontiguousarray(np.rot90(img, k))


def map_box(box, rot, w, h):
    """原坐标系（宽 w 高 h）的框 → 顺时针转 rot 度后的坐标系。"""
    x0, y0, x1, y1 = (float(v) for v in box)
    rot = int(rot or 0) % 360
    if rot == 90:
        return [h - y1, x0, h - y0, x1]
    if rot == 180:
        return [w - x1, h - y1, w - x0, h - y0]
    if rot == 270:
        return [y0, w - x1, y1, w - x0]
    return [x0, y0, x1, y1]


def unmap_box(box, rot, w, h):
    """map_box 的逆：摆正后坐标系的框 → 原坐标系（原图宽 w 高 h）。"""
    x0, y0, x1, y1 = (float(v) for v in box)
    rot = int(rot or 0) % 360
    if rot == 90:
        return [y0, h - x1, y1, h - x0]
    if rot == 180:
        return [w - x1, h - y1, w - x0, h - y0]
    if rot == 270:
        return [w - y1, x0, w - y0, x1]
    return [x0, y0, x1, y1]


def _detect(ocr, small):
    """只检测：返回 [(检测分, [x0,y0,x1,y1]), ...]，按检测分降序。"""
    res = _call(ocr, small, use_det=True, use_cls=False, use_rec=False)
    boxes = getattr(res, "boxes", None)
    if boxes is None:
        return []
    scores = _as_list(getattr(res, "scores", None))
    out = []
    for i, q in enumerate(_as_list(boxes)):
        xs = [float(p[0]) for p in q]
        ys = [float(p[1]) for p in q]
        if not xs or not ys:
            continue
        sc = 0.0
        if i < len(scores):
            try:
                sc = float(scores[i])
            except (TypeError, ValueError):
                sc = 0.0
        out.append((sc, [min(xs), min(ys), max(xs), max(ys)]))
    out.sort(key=lambda t: -t[0])
    return out


def _frac(boxes):
    """横框占比、竖框占比（分母是全部框数）。"""
    n = len(boxes)
    if not n:
        return 0.0, 0.0
    hs = vs = 0
    for b in boxes:
        w, h = b[2] - b[0], b[3] - b[1]
        if w <= 0 or h <= 0:
            continue
        if w >= h * ASPECT:
            hs += 1
        elif h >= w * ASPECT:
            vs += 1
    return hs / float(n), vs / float(n)


def _probe(ocr, img, boxes, rot, w, h, sample=SAMPLE):
    """候选方向试读：按 rot 转图、换算框、裁出重识别，返回平均置信度。"""
    im = rotate_quarter(img, rot) if rot else img
    ih, iw = im.shape[:2]
    scores = []
    for b in boxes[:sample]:
        x0, y0, x1, y1 = map_box(b, rot, w, h)
        pad = max(3.0, CROP_PAD_FRAC * max(1.0, min(x1 - x0, y1 - y0)))
        xa, ya = max(0, int(x0 - pad)), max(0, int(y0 - pad))
        xb, yb = min(iw, int(x1 + pad) + 1), min(ih, int(y1 + pad) + 1)
        if xb - xa < 6 or yb - ya < 6:
            continue
        crop = np.ascontiguousarray(im[ya:yb, xa:xb])
        try:
            res = _call(ocr, crop, use_det=False, use_cls=False, use_rec=True)
        except Exception:
            scores.append(0.0)
            continue
        txts = _as_list(getattr(res, "txts", None))
        scs = _as_list(getattr(res, "scores", None))
        t = str(txts[0]) if txts else ""
        try:
            sc = float(scs[0]) if (t.strip() and scs) else 0.0
        except (TypeError, ValueError):
            sc = 0.0
        scores.append(sc)
    return (sum(scores) / len(scores)) if scores else 0.0


def detect(img_rgb, ocr, debug=False, mode="auto"):
    """判整页方向。返回 (rot, info)：rot 为顺时针要转的角度（0=不动）；info 留痕用。

    任何一步出异常都退回 (0, info)：方向判不了只是不转，不能把整页转换弄挂。
    """
    info = {"mode": str(mode)}
    if str(mode or "auto").strip().lower() in _MODES_OFF or ocr is None:
        return 0, info
    if img_rgb is None or getattr(img_rgb, "size", 0) == 0:
        return 0, info
    h, w = img_rgb.shape[:2]
    k = float(LONG_EDGE) / max(h, w)
    small = img_rgb
    if k < 1.0:
        try:
            import cv2
            small = cv2.resize(img_rgb, (max(1, int(w * k)), max(1, int(h * k))),
                               interpolation=cv2.INTER_AREA)
        except Exception:
            step = max(2, int(round(1.0 / k)))
            small = np.ascontiguousarray(img_rgb[::step, ::step])
            k = small.shape[1] / float(w)
    try:
        det = _detect(ocr, small)
    except Exception as e:
        info["error"] = str(e)
        return 0, info
    if len(det) < MIN_BOXES:
        info["n"] = len(det)
        return 0, info
    boxes = [[b[0] / k, b[1] / k, b[2] / k, b[3] / k] for _sc, b in det]
    hf, vf = _frac(boxes)
    info.update({"n": len(boxes), "h": round(hf, 2), "v": round(vf, 2)})
    if vf >= V_FRAC_MIN and hf <= V_HFRAC_MAX:
        cands = (90, 270)
    elif hf >= H_FRAC_MIN:
        cands = (180,)
    else:
        return 0, info
    base = _probe(ocr, img_rgb, boxes, 0, w, h)
    info["base"] = round(base, 3)
    if base >= 1.0 - COMMIT_MARGIN:
        return 0, info          # 原方向已经读得很好，任何候选都高不出 0.12
    best_rot, best = 0, base
    for c in cands:
        sc = _probe(ocr, img_rgb, boxes, c, w, h)
        info["r%d" % c] = round(sc, 3)
        if sc > best:
            best_rot, best = c, sc
    if (best_rot and best >= base + COMMIT_MARGIN
            and best >= base * COMMIT_RATIO and best >= MIN_CAND_CONF):
        info["rot"] = best_rot
        if debug:
            print(f"[orient] {best_rot}deg (base={base:.2f} best={best:.2f})")
        return best_rot, info
    return 0, info
