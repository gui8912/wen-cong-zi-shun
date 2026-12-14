# -*- coding: utf-8 -*-
"""数字与编号专项校验：认字对了，数字也可能错。

OCR 认错一个偏旁，人一眼就看出不对；可数字错一位（3 万变 30 万、第 3 条跳成第 5 条），
字形上完全正常，只有对着原件逐位比才看得见——校对最怕的正是这种「看起来没问题」。
本模块只读文本、不碰版面，把四类可疑点连同页码、原句、可疑片段交给人：

1. 序号连续性：一、二、三 / （一）（二）/ 1. 2. 跳号、重号、倒退
2. 序号体例：同一层级先「一、」后「1.」（公文里算硬错，读起来像换了个人写）
3. 大写与小写金额互校：人民币叁万圆整 vs 30000 元
4. 数字书写可疑：全角数字、千分位错位、小数点多写一个、金额小数超过两位

不做的事：不猜正确值、不改字、不跨段硬凑（大写在一段、小写在另一段的合同式写法
留给人工，本模块只比同一段内的）。
"""
from __future__ import annotations

import re

# --------------------------------------------------------------------------- #
# 中文数字
# --------------------------------------------------------------------------- #
_D = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5,
      "六": 6, "七": 7, "八": 8, "九": 9,
      "壹": 1, "贰": 2, "叁": 3, "肆": 4, "伍": 5, "陆": 6, "柒": 7, "捌": 8, "玖": 9}
_U = {"十": 10, "百": 100, "千": 1000, "拾": 10, "佰": 100, "仟": 1000}


def cn_int(s: str):
    """「十一」→11、「叁佰」→300。认不出返回 None（不知道就别报）。"""
    if not s:
        return None
    total, cur = 0, 0
    for ch in s:
        if ch in _D:
            cur = _D[ch]
        elif ch in _U:
            total += (cur or 1) * _U[ch]
            cur = 0
        else:
            return None
    return total + cur


def _seg(s: str) -> int:
    total, cur = 0, 0
    for ch in s:
        if ch in _D:
            cur = _D[ch]
        elif ch in _U:
            total += (cur or 1) * _U[ch]
            cur = 0
    return total + cur


def _big(s: str) -> int:
    """带万/亿的大写金额整数部分。"""
    if "亿" in s:
        a, _, b = s.partition("亿")
        return _big(a) * 100000000 + (_big(b) if b else 0)
    if "万" in s:
        a, _, b = s.partition("万")
        return _seg(a) * 10000 + (_seg(b) if b else 0)
    return _seg(s)


def money_of_upper(raw: str):
    """大写金额 → 元（float）；缺「圆/元」或认不出返回 None。"""
    s = raw.replace("圓", "圆").replace(" ", "")
    m = re.search(r"([零壹贰叁肆伍陆柒捌玖拾佰仟万亿]+)[圆元]([零壹贰叁肆伍陆柒捌玖角分整正]*)", s)
    if not m:
        return None
    v = float(_big(m.group(1)))
    tail = m.group(2) or ""
    j = re.search(r"([零壹贰叁肆伍陆柒捌玖])角", tail)
    f = re.search(r"([零壹贰叁肆伍陆柒捌玖])分", tail)
    if j:
        v += _D[j.group(1)] / 10
    if f:
        v += _D[f.group(1)] / 100
    return round(v, 2)


def fmt_money(v: float) -> str:
    """30000 → 30,000 元；234567.89 → 234,567.89 元。"""
    if v is None:
        return "?"
    if abs(v - round(v)) < 1e-9:
        return "{:,} 元".format(int(round(v)))
    return "{:,.2f} 元".format(v)


# --------------------------------------------------------------------------- #
# 序号
# --------------------------------------------------------------------------- #
# (层级, 体例名, 正则)。层级越小越外：章(0) > 一、(1) > （一）(2) > 1.(3) > （1）(4) > ①(5)
# 「1.」和「（1）」必须分成两层：它们常同文出现，混在一层会被判成重号。
_MARKS = [
    (0, "第X章", re.compile(r"^第([一二三四五六七八九十百]+)[章节篇]")),
    (1, "一、", re.compile(r"^([一二三四五六七八九十百]+)、")),
    (2, "（一）", re.compile(r"^[（(]([一二三四五六七八九十百]+)[）)]")),
    (3, "1.", re.compile(r"^(\d{1,3})[．.、](?!\d)")),
    (4, "（1）", re.compile(r"^[（(](\d{1,3})[）)]")),
    (5, "①", re.compile(r"^([①-⑳])")),
]

_CN = "零一二三四五六七八九"
_CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"

# 类型标签：报告和界面共用一份，别各写各的（同一个 kind 两处叫法不同，人对不上）
KIND_LABEL = {
    "money": "金额大小写对不上",
    "numfmt": "数字写法可疑",
    "seq": "序号不连续",
    "numstyle": "序号体例变了",
}


def cn_str(n: int) -> str:
    """11 → 十一。序号补缺时按同一体例把数字写回中文。"""
    if n < 10:
        return _CN[n]
    if n < 20:
        return "十" + (_CN[n % 10] if n % 10 else "")
    if n < 100:
        return _CN[n // 10] + "十" + (_CN[n % 10] if n % 10 else "")
    return str(n)


def fmt_mark(style: str, n: int) -> str:
    """按体例把序号补全：「（一）」「三、」「1.」「②」。"""
    if style == "一、":
        return cn_str(n) + "、"
    if style == "（一）":
        return "（%s）" % cn_str(n)
    if style == "1.":
        return "%d." % n
    if style == "（1）":
        return "（%d）" % n
    if style == "①":
        return _CIRCLED[n - 1] if 1 <= n <= 20 else str(n)
    if style == "第X章":
        return "第%s章" % cn_str(n)
    return str(n)


def _variant(raw: str) -> str:
    """序号的「体例」：数字一律抹成 N，只留外壳。

    「（一）」和「(一)」在中文公文里是两个体例（一个全角一个半角），
    「1.」和「1、」也是。只看 style 名分不出来——那两者在 style 里都叫「1.」，
    于是「体例变了」这条检查永远不会触发，等于没写。
    """
    if raw and raw[0] in _CIRCLED:
        return "①"
    v = re.sub(r"[零一二三四五六七八九十百]+", "N", raw or "")
    return re.sub(r"\d+", "N", v)


def line_marker(text: str):
    """行首序号 → (层级, 体例, 数字, 原始片段)；没有序号返回 None。"""
    s = (text or "").lstrip("　 \t")
    for level, style, rx in _MARKS:
        m = rx.match(s)
        if not m:
            continue
        raw = m.group(0)
        if style == "①":
            return level, style, _CIRCLED.index(raw) + 1, raw
        num = cn_int(m.group(1)) if not m.group(1).isdigit() else int(m.group(1))
        if num is None:
            continue
        return level, style, num, raw
    return None


# --------------------------------------------------------------------------- #
# 文本级检查
# --------------------------------------------------------------------------- #
_LOW_MONEY = re.compile(r"(?:[¥￥]\s*)?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(亿元|万元|元)")
_UPPER_MONEY = re.compile(r"[零壹贰叁肆伍陆柒捌玖拾佰仟万亿]{2,}[圆元][零壹贰叁肆伍陆柒捌玖角分整正]*")
_FULLWIDTH = re.compile(r"[０-９]+")
# 带逗号的数字：整串拿出来验「三位一隔」，而不是就近抓两个数字——
# 就近抓只能报出「2,34」，前一位是怎么来的人看不见。
_COMMA_NUM = re.compile(r"\d+(?:,\d+)+")
_GOOD_COMMA = re.compile(r"^\d{1,3}(?:,\d{3})*$")
_TWO_DOTS = re.compile(r"\d+\.\d+\.\d+")
_LONG_DEC = re.compile(r"(?:[¥￥]\s*\d[\d,]*|\d[\d,]*)\.\d{3,}")


def money_values(text: str):
    """文本里的小写金额 → [(元, 原文)]。只认带单位的，避免把条款号当钱。"""
    out = []
    for m in _LOW_MONEY.finditer(text or ""):
        unit = m.group(3)
        try:
            base = float(m.group(1).replace(",", ""))
        except ValueError:
            continue
        frac = float("0." + m.group(2)) if m.group(2) else 0.0
        mul = {"亿元": 100000000.0, "万元": 10000.0, "元": 1.0}[unit]
        out.append((round((base + frac) * mul, 2), m.group(0).strip()))
    return out


def _issue(kind, blk, why, hit=""):
    return {"kind": kind, "page": int(blk.get("page") or 0), "blk": blk.get("blk"),
            "where": blk.get("where") or "para", "text": blk.get("text") or "",
            "cell": blk.get("cell") or "", "hit": hit, "why": why}


def check_text_level(blk):
    """单块内的金额互校与数字书写。"""
    out, tx = [], blk.get("text") or ""

    ups = _UPPER_MONEY.findall(tx)
    lows = money_values(tx)
    if ups and lows:
        up_vals = [(raw, money_of_upper(raw)) for raw in ups]
        up_vals = [(r, v) for r, v in up_vals if v is not None]
        low_set = {v for v, _ in lows}
        for raw, v in up_vals:
            if any(abs(v - lv) < 0.01 for lv in low_set):
                continue
            lv, lraw = lows[0]
            # 只报一处：同一段里大写小写对不上，写清两个数各是多少
            out.append(_issue("money", blk,
                              "大写「%s」= %s，同段小写是「%s」= %s，两边对不上"
                              % (raw, fmt_money(v), lraw, fmt_money(lv)), raw))
            break

    for m in _FULLWIDTH.finditer(tx):
        out.append(_issue("numfmt", blk,
                          "全角数字「%s」：导出后与半角数字不是同一个数，检索/对账都对不上" % m.group(0),
                          m.group(0)))
    for m in _COMMA_NUM.finditer(tx):
        tok = m.group(0)
        if _GOOD_COMMA.match(tok):
            continue
        out.append(_issue("numfmt", blk,
                          "千分位用错「%s」：三位一隔，错一位就读成另一个数" % tok, tok))
    for m in _TWO_DOTS.finditer(tx):
        out.append(_issue("numfmt", blk, "小数点多写了一个「%s」" % m.group(0), m.group(0)))
    for m in _LONG_DEC.finditer(tx):
        if _TWO_DOTS.search(m.group(0)):
            continue
        out.append(_issue("numfmt", blk,
                          "金额小数超过两位「%s」：要么多打一位，要么前面少个分隔" % m.group(0),
                          m.group(0)))
    return out


def check_sequence(blocks):
    """序号连续性 + 体例一致。返回可疑条目。"""
    out, last = [], {}
    for b in blocks:
        mk = line_marker(b.get("text"))
        if not mk:
            continue
        lvl, style, num, raw = mk
        # 上级出现 = 下级重新开始，清掉更深的层，别拿上一节的 1. 来比这一节的 1.
        for deeper in [k for k in list(last) if k > lvl]:
            del last[deeper]
        prev = last.get(lvl)
        if prev:
            pnum, pstyle, pvar, ppage, praw = prev
            # 自检报告里段落没有页码（docx 不带页号），别硬写「第 0 页」
            at = ("（第 %d 页）" % ppage) if ppage else ""
            if num == pnum:
                out.append(_issue("seq", b,
                                  "重号：前一条已经是「%s」%s，这里又是「%s」" % (praw, at, raw), raw))
            elif num < pnum:
                out.append(_issue("seq", b,
                                  "倒退：前一条是「%s」%s，这里回到「%s」" % (praw, at, raw), raw))
            elif num > pnum + 1:
                nums = list(range(pnum + 1, num))
                head = "跳号：前一条是「%s」%s，这里直接「%s」，" % (praw, at, raw)
                if len(nums) > 4:
                    why = head + "从「%s」到「%s」缺 %d 条" % (
                        fmt_mark(style, nums[0]), fmt_mark(style, nums[-1]), len(nums))
                else:
                    why = head + "缺「%s」" % "".join(fmt_mark(style, i) for i in nums)
                out.append(_issue("seq", b, why, raw))
            # 同号不同写法（「1.」和「1、」）不去再说一遍体例：重号那条文案里
            # 两个写法都摆着，说两遍只是把清单撑长。
            if _variant(raw) != pvar and num != pnum:
                out.append(_issue("numstyle", b,
                                  "体例变了：同一层级前一条写「%s」，这一条写「%s」"
                                  % (praw, raw), raw))
        last[lvl] = (num, style, _variant(raw), int(b.get("page") or 0), raw)
    return out


def check_texts(blocks):
    """blocks: [{blk, page, text, where}] → 疑点列表（按页、块顺序）。"""
    items = []
    for b in blocks or []:
        if not (b.get("text") or "").strip():
            continue
        items.extend(check_text_level(b))
    items.extend(check_sequence([b for b in blocks or [] if (b.get("where") or "para") == "para"]))
    items.sort(key=lambda x: (x.get("page") or 0, x.get("blk") if x.get("blk") is not None else 0))
    return items
