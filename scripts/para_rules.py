# -*- coding: utf-8 -*-
"""断行重排判据（段落级）——折行合并 / 分段保护。

口径来源：`scanned-pdf-ocr` 技能 references/workflow.md 3.3–3.5（同一用户长期
在用的重排规则），落到本项目的 OCR 行对象上。几何判据仍由
`pdf_to_word.lines_to_paragraphs` 提供，本模块只给出"该不该并"的裁决。

判据分三类，按优先级裁决：
  1. 强制类（不看几何）：禁行首标点必须并回上段；标题/落款/西文边界必须断开。
  2. 标点类：行尾终止标点 -> 断；弱标点 + 行明显不满 -> 断。
  3. 几何类：行距、横向重叠、相对左边界。

本模块在原口径上补了两条改进（原口径没有、实测更稳）：
  * **相对左边界**：缩进判据拿"本行 x0 与上一行 x0 之差"比，而不是与页左边界比。
    表单类版面（标签 + 右对齐取值）续行本来就停在取值列上，按页左边界判会误拆。
  * **短行护体**：行尾已接近右边界（≥92% 行宽）时，即使以分号/冒号结尾也按折行处理，
    只有明显短行才认作段末——避免长段落被分号误切。
"""

import re

# ---------------------------------------------------------------- 字符集
INVISIBLE = (
    "\u00ad"      # soft hyphen
    "\u200b\u200c\u200d\u2060\ufeff"   # 零宽空格 / 不连字 / 连字 / BOM
    "\u200e\u200f\u202a\u202b\u202c\u202d\u202e"  # 双向控制符
    "\u2061\u2062\u2063\u2064"
)

STRONG_END = "。！？!?…"                       # 强终止：一出现就是段末
WEAK_END = "；;：:，,、）》〕】」』〉%)）"        # 弱终止：需配合"行不满"才判段末
HEAD_START = "，,。、；;：:！!？?）》〕】」』〉%)）"  # 禁行首（避头尾）
ASCII_ALNUM = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")

# 标题块标记：第X章/节/条/款/项/篇、一、 （一） 1. （1） ①
_RE_HEADING = re.compile(
    r"^\s*(第[一二三四五六七八九十百零〇\d]+[章节条款项篇部]"
    r"|[一二三四五六七八九十]+[、.]"
    r"|[（(][一二三四五六七八九十\d]+[）)]"
    r"|\d+[.、)）]"
    r"|[①②③④⑤⑥⑦⑧⑨⑩])"
)
_RE_PUNCT = re.compile(r"[。，、；：？！,.;:!?…]")
_RE_DATE = re.compile(
    r"^[（(]?\s*(\d{4}|[一二三四五六七八九〇零]{4})\s*年\s*\d{1,2}\s*月"
    r"(\s*\d{1,2}\s*日)?\s*[）)]?$"
)
_RE_UNIT_TAIL = ("局", "委员会", "办公室", "公司", "政府", "法院", "检察院",
                 "中心", "协会", "学会", "医院", "学校", "大学", "研究院", "所")


# ---------------------------------------------------------------- 文本清理
def strip_invisible(text: str) -> str:
    """剔除 PDF 带出的不可见字符。这类字符会打断"整行纯数字"等整行判定。"""
    if not text:
        return ""
    out = text
    for ch in INVISIBLE:
        out = out.replace(ch, "")
    return out.replace("\t", " ").replace("\u3000", " ")


_GUARD = "\ue000"          # 私有区哨兵：正常公文正文里不会出现


def clean_cjk_spaces(text: str) -> str:
    """清理"汉字 + 空格 + 汉字"的孤立空格。

    但保护"第X章 总则"这类编号后空格：先挖出来再放回，避免把标题的间隔吃掉。
    占位符用私有区字符而不是 "\\x00%d\\x00"：后者既可能与极端文本碰撞，
    NUL 又不会被 strip_invisible 剔掉。原文若真含哨兵，则跳过保护只做普通清理。
    """
    if not text:
        return ""
    keep = []
    guarded = _GUARD not in text

    def _hold(m):
        keep.append(m.group(0))
        return _GUARD + chr(0xE100 + len(keep) - 1) + _GUARD

    tmp = (re.sub(r"第[一二三四五六七八九十百零〇\d]+[章节条款项篇]\s+", _hold, text)
           if guarded else text)
    # 最多 5 轮，命中一轮才跑下一轮（大文档下这是最有效的提速手段）
    for _ in range(5):
        new = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", tmp)
        if new == tmp:
            break
        tmp = new
    for i, k in enumerate(keep):
        tmp = tmp.replace(_GUARD + chr(0xE100 + i) + _GUARD, k)
    return tmp


def join_parts(parts) -> str:
    """段内多行接起来：两侧都是西文字母/数字时补一个空格，其余直接接。"""
    out = ""
    for p in parts:
        p = (p or "").strip()
        if not p:
            continue
        if not out:
            out = p
            continue
        a, b = out[-1], p[0]
        out += (" " if (a in ASCII_ALNUM and b in ASCII_ALNUM) else "") + p
    return out


# ---------------------------------------------------------------- 单条判据
def ends_strong(text: str) -> bool:
    t = (text or "").rstrip()
    return bool(t) and t[-1] in STRONG_END


def ends_weak(text: str) -> bool:
    t = (text or "").rstrip()
    return bool(t) and t[-1] in WEAK_END


def starts_forbidden(text: str) -> bool:
    t = (text or "").lstrip()
    return bool(t) and t[0] in HEAD_START


def is_heading_like(text: str, max_len: int = 20) -> bool:
    """标题行：块标记开头 + 短 + 基本没有句读标点。"""
    t = (text or "").strip()
    if not t or len(t) > max_len:
        return False
    if not _RE_HEADING.match(t):
        return False
    return not _RE_PUNCT.search(t)


def is_signature_like(text: str, max_len: int = 25) -> bool:
    """落款：日期行，或短小的单位行（以局/委/公司/办公室等结尾）。"""
    t = (text or "").strip()
    if not t:
        return False
    if _RE_DATE.match(t):
        return True
    if len(t) <= max_len and not _RE_PUNCT.search(t) and t.endswith(_RE_UNIT_TAIL):
        return True
    return False


def ascii_boundary(prev_text: str, cur_text: str) -> bool:
    """西文保护：上段行尾与下段行首都是半角字母/数字时，不并。"""
    a = (prev_text or "").rstrip()
    b = (cur_text or "").lstrip()
    return bool(a) and bool(b) and a[-1] in ASCII_ALNUM and b[0] in ASCII_ALNUM


def ragged_ratio(x1: float, right_edge: float) -> float:
    """行尾占版心宽的比例：接近 1 说明是自然折行，明显小说明是段末行。"""
    if not right_edge or right_edge <= 0:
        return 1.0
    return max(0.0, min(1.0, float(x1) / float(right_edge)))


# ---------------------------------------------------------------- 裁决
def should_merge(prev, cur, geo_merge: bool, same_row: bool = False,
                 prev_ragged: float = 1.0, cur_dx: float = 0.0,
                 tol: float = 12.0, same_page: bool = True,
                 debug: bool = False) -> bool:
    """判断 cur 这一行是否应并入上一行所在的段落。

    prev / cur 是带 .text / .x0 / .x1 的行对象。geo_merge 由几何判据给出。
    """
    ptext = getattr(prev, "text", "") or ""
    ctext = getattr(cur, "text", "") or ""

    # ① 禁行首标点：必须并回，避头尾是硬规则
    if starts_forbidden(ctext):
        return _out(True, "禁行首标点", debug)

    # ② 同一视觉行（基线几乎相同）：这两块是同一行被 OCR 切开的碎片，
    #    表单里的"标签 + 取值"（备案日期：2023年02月 02）就属此类。
    #    必须排在标题/落款判定之前——否则取值被认成"落款日期"会把一行拆开。
    if same_row:
        return _out(True, "同一视觉行", debug)

    # ③ 上一行是标题 / 落款：绝不吞下一行
    if is_heading_like(ptext) or is_signature_like(ptext):
        return _out(False, "上行为标题/落款", debug)

    # ④ 本行是标题 / 落款：独立成段
    if is_heading_like(ctext) or is_signature_like(ctext):
        return _out(False, "本行为标题/落款", debug)

    # ⑤ 上一行以强终止标点收尾：段末
    if ends_strong(ptext):
        return _out(False, "上行强终止标点", debug)

    # ⑥ 弱终止标点：只有行明显不满（<92% 版心宽）才算段末
    if ends_weak(ptext) and prev_ragged < 0.92:
        return _out(False, "弱标点+短行", debug)

    # ⑦ 西文边界：两侧都是半角字母/数字时通常不并。但**顶满版心的行**说明是英文
    #    段落的自然折行（中文文档里夹的英文段落很常见），仍按折行并回去——
    #    只有明显短行才按"两条独立西文条目"断开。
    if ascii_boundary(ptext, ctext) and prev_ragged < 0.95:
        return _out(False, "西文边界", debug)

    # ⑧ 跨页：上一行几乎顶满、本行不缩进、上一行无终止标点，才续段。
    #    这里不能再把 geo_merge 当条件：调用方的 geo 含 same_page，跨页时恒为
    #    False，那样整条跨页续段就成了死分支。
    if not same_page:
        ok = (prev_ragged >= 0.90 and abs(cur_dx) <= tol
              and not ends_strong(ptext) and not ends_weak(ptext))
        return _out(ok, "跨页续段" if ok else "换页", debug)

    return _out(geo_merge, "几何判据", debug)


_LAST_REASON = [""]


def _out(v: bool, why: str, debug: bool) -> bool:
    _LAST_REASON[0] = why
    if debug:
        print(f"[para] {'并' if v else '断'} <- {why}")
    return v


def last_reason() -> str:
    return _LAST_REASON[0]
