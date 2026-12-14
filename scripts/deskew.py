# -*- coding: utf-8 -*-
"""歪斜纠偏（deskew）：估计整页文本行的倾斜角，按同尺寸旋转摆正。

为什么必须"同尺寸"旋转
----------------------
本流水线里所有坐标（行框 / 表框 / 图形框 / 底稿 box）都在 300dpi 像素空间，
逐页对照页签、SVG 叠加层、表格裁剪全按这套坐标画。如果旋转把图像撑大，
坐标与像素就对不上，叠加层会整体偏移。所以这里固定 warpAffine 输出尺寸不变，
新增的边角用纸白填充——代价只是四角多出一点白，换来的是整套坐标不用改。

估计方法
--------
文本行的水平投影在"行与行之间"有强谷。把二值墨迹图绕页面中心转各个角度，
行投影的起伏（相邻行和的平方差之和）最大时，行最平、角度最准。
先用 1° 粗扫再 0.1° 细化，缩到 1/4 尺度算，单页约 10ms。

守门条件（宁可不动，不要瞎转）
------------------------------
1. 墨迹占比太低（空白页 / 纯图页）不判；
2. 最优角度收益不到 2% 不转（说明本来就是平的）；
3. |角度| < 0.3° 不转（转了只添插值模糊）；
4. |角度| > 6° 不转（那是拍照拍歪了，投影法也会被插图带偏，交给人工）。
"""
import cv2
import numpy as np

MAX_ANGLE = 6.0        # 超过这个角度不做：拍照歪斜靠投影法不可靠
MIN_ANGLE = 0.30       # 小于这个角度不做：只添插值模糊，没有收益
MIN_GAIN = 0.02        # 最优角相对 0° 的投影起伏提升下限
MIN_INK = 0.002        # 墨迹占比下限
MAX_INK = 0.60         # 墨迹占比上限（整页黑框/大面积底纹时投影无意义）


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    """墨迹二值图（1 = 墨）。用 Otsu 而不是固定阈值：扫描件底色深浅差别很大。"""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return (bw > 0).astype(np.uint8)


def _projection_score(mask: np.ndarray, angle: float) -> float:
    """把墨迹图转 angle 度后的行投影起伏。越大 = 行越聚成水平带。"""
    if angle:
        h, w = mask.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        rot = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    else:
        rot = mask
    rows = rot.sum(axis=1, dtype=np.float64)
    if rows.size < 4:
        return 0.0
    return float(np.square(np.diff(rows)).sum())


def estimate_skew(img_rgb: np.ndarray, max_angle: float = MAX_ANGLE) -> float:
    """返回建议旋转角（度，正值=逆时针）。0.0 表示不必转。"""
    angle, gain = estimate_skew_raw(img_rgb, max_angle)
    # 门槛在这里卡：小角度只添插值模糊，收益不到 2% 说明本来就是平的
    if abs(angle) < MIN_ANGLE or gain < 1.0 + MIN_GAIN:
        return 0.0
    return angle


def estimate_skew_raw(img_rgb: np.ndarray,
                      max_angle: float = MAX_ANGLE):
    """不做阈值过滤的倾斜估计，返回 (角度, 收益倍数)。

    纠偏要"宁可不动"，因此上面那个函数带三道门槛；但**体检**要的是原始结论：
    1.2° 的值不值得转是一回事，这页到底歪没歪是另一回事，不能拿 0 去糊弄人。
    """
    if img_rgb is None or getattr(img_rgb, "size", 0) == 0:
        return 0.0, 1.0
    gray = img_rgb if img_rgb.ndim == 2 else cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    # 缩到长边 ~800px：角度精度足够，代价降到 1/16
    k = 800.0 / max(h, w) if max(h, w) > 800 else 1.0
    if k < 1.0:
        gray = cv2.resize(gray, (max(1, int(w * k)), max(1, int(h * k))),
                          interpolation=cv2.INTER_AREA)
    mask = _ink_mask(gray)
    ink = float(mask.mean())
    if ink < MIN_INK or ink > MAX_INK:
        return 0.0, 1.0

    base = _projection_score(mask, 0.0)
    if base <= 0:
        return 0.0, 1.0

    # 粗扫 1°
    best_a, best_s = 0.0, base
    a = -max_angle
    while a <= max_angle + 1e-9:
        s = _projection_score(mask, a)
        if s > best_s:
            best_a, best_s = a, s
        a += 1.0
    # 细化 0.1°（在粗扫最优点 ±1° 内）
    a = best_a - 1.0
    while a <= best_a + 1.0 + 1e-9:
        s = _projection_score(mask, a)
        if s > best_s:
            best_a, best_s = a, s
        a += 0.1

    if best_s <= base:
        return 0.0, 1.0
    return round(float(best_a), 2), round(float(best_s / base), 3)


def rotate_keep_size(img_rgb: np.ndarray, angle: float) -> np.ndarray:
    """按 angle 度旋转，输出尺寸与原图一致，空处填纸白。"""
    if not angle:
        return img_rgb
    h, w = img_rgb.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    border = (255, 255, 255) if img_rgb.ndim == 3 else 255
    return cv2.warpAffine(img_rgb, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def rotate_box(box, angle: float, size) -> list:
    """把 canonical 像素框按同一变换转过去（用于印章区域等附带标注）。"""
    if not angle:
        return list(box)
    w, h = size
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    pts = np.array([[box[0], box[1]], [box[2], box[1]],
                    [box[2], box[3]], [box[0], box[3]]], dtype=np.float64)
    rot = pts @ m[:, :2].T + m[:, 2]
    return [float(rot[:, 0].min()), float(rot[:, 1].min()),
            float(rot[:, 0].max()), float(rot[:, 1].max())]


def maybe_deskew(img_rgb: np.ndarray, mode: str = "auto"):
    """按 mode 处理：auto 估计后纠偏；off 不动；数字=强制角度。

    返回 (img, angle)；angle 为该页实际使用的旋转角（0 表示没转）。
    """
    mode = (mode or "auto").strip().lower()
    if mode in ("off", "0", "no", "none"):
        return img_rgb, 0.0
    if mode == "auto":
        angle = estimate_skew(img_rgb)
    else:
        try:
            angle = float(mode)
        except ValueError:
            angle = 0.0
        angle = max(-MAX_ANGLE, min(MAX_ANGLE, angle))
    if not angle:
        return img_rgb, 0.0
    return rotate_keep_size(img_rgb, angle), angle
