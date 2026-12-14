# -*- coding: utf-8 -*-
"""Markdown 定稿出口：与 docx_style.py 平行的第二个输出后端。

为什么单独成模块：同一份 Block 列表可以出 Word 也可以出 Markdown，
两条出口必须共用同一套块顺序 / 标题分级 / 表格口径，否则"同一任务换个格式"
会得到两套结构。这里只负责排版，不做任何识别或合并判断。

口径（与 docx 保持一致）：
  * 标题 level 1..4 -> ``#`` ~ ``####``，标题前后各空一行；
  * 正文段落 -> 单段文本，段落之间空一行（不写缩进，Markdown 无首行缩进语义）；
  * 表格 -> GitHub 风格表格，首行当表头，列数补齐，单元格内 ``|`` 转义、
    换行转 ``<br>``（Markdown 表格不能跨行）；
  * 插图 -> ``![图 p3](figures/p003_f1.png)``，路径相对 md 文件所在目录。

只依赖标准库，可在任何解释器上跑，不需要 python-docx。
"""
import os
from typing import List


def _cell(v: str) -> str:
    """单元格转义：竖线会截断列，换行会让 GFM 表格失效。"""
    s = (v or "").replace("\\", "\\\\").replace("|", "\\|")
    return s.replace("\r\n", "\n").replace("\n", "<br>").replace("\r", "<br>").strip()


def _table(rows: List[List[str]]) -> str:
    ncol = max((len(r) for r in rows), default=0)
    if ncol == 0:
        return ""
    body = [[_cell(r[i] if i < len(r) else "") for i in range(ncol)] for r in rows]
    head, rest = body[0], body[1:]
    lines = ["| " + " | ".join(head) + " |",
             "| " + " | ".join("---" for _ in range(ncol)) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rest]
    return "\n".join(lines)


def _figure(b, out_dir: str) -> str:
    """插图：md 里只放相对路径，换机器/换目录都能打开。"""
    if not b.img:
        return ""
    try:
        rel = os.path.relpath(b.img, out_dir)
    except Exception:
        rel = b.img
    rel = rel.replace(os.sep, "/")
    alt = f"图 p{b.page + 1}" if b.page is not None else "图"
    return f"![{alt}]({rel})"


def write_markdown(blocks: List, out_path: str) -> None:
    """把 Block 列表写成 Markdown；out_path 的父目录也放 figures/ 截图。"""
    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    parts: List[str] = []
    for b in blocks:
        if b.kind == "para" and (b.text or "").strip():
            # 段落里的换行 = 工作台按的回车，按多段输出；行首缩进空白去掉
            # （Markdown 没有首行缩进语义，留着只会在各渲染器里长两格）。
            lines = [x.strip(" \t\u3000\u00a0") for x in b.text.splitlines()]
            lines = [x for x in lines if x]
            if not lines:
                continue
            if b.level:
                lv = max(1, min(4, int(b.level)))
                parts.append("#" * lv + " " + lines[0])
            else:
                parts.extend(lines)
        elif b.kind == "table" and b.rows:
            t = _table(b.rows)
            if t:
                parts.append(t)
        elif b.kind == "figure":
            f = _figure(b, out_dir)
            if f:
                parts.append(f)
    # 段间一个空行；表格/插图自身已含换行，靠 join("\n\n") 统一隔开
    md = "\n\n".join(parts).rstrip() + "\n"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
