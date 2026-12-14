# -*- coding: utf-8 -*-
"""定稿版式口径（公文体）——所有 .docx 输出统一走这里。

口径来源：`scanned-pdf-ocr` 技能的 references/workflow.md 7.1 与
references/build_template.py（同一用户长期在用的排版规范），本模块把它
固化成常量 + 三个小函数，避免每次生成脚本各写一套。

一句话规格：
    A4、四边 20mm 页边距、无页码；正文四号(14pt)宋体 + 西文 Times New Roman、
    两端对齐、首行缩进 2 字符、段前段后 0、行距固定值 21 磅、取消孤行控制；
    标题三级：16pt 黑体居中 / 14pt 黑体居中 / 14pt 宋体加粗缩进；表内小四居中。
"""

from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

# ---------------------------------------------------------------- 版式常量
CN_FONT = "宋体"
HEI_FONT = "黑体"
EN_FONT = "Times New Roman"

BODY_PT = 14            # 四号
CH_PT = 16              # 三号（1 级标题）
TABLE_PT = 12           # 小四
LINE_PT = 21            # 固定值行距（磅）
HEAD_BEFORE_PT = 10     # 标题段前
ZERO = Pt(0)

PAGE_W_MM, PAGE_H_MM = 210, 297          # A4
MARGIN_MM = 20                            # 四边一律 20mm

# 标题等级 -> (字号, 中文字体, 是否加粗, 是否居中, 首行缩进字符数, 段前)
HEADING_SPEC = {
    1: (CH_PT,   HEI_FONT, False, True,  0, HEAD_BEFORE_PT),   # 章：三号黑体不加粗居中
    2: (BODY_PT, HEI_FONT, False, True,  0, HEAD_BEFORE_PT),   # 节：四号黑体不加粗居中
    3: (BODY_PT, CN_FONT,  True,  False, 2, HEAD_BEFORE_PT),   # 小标题：四号宋体加粗缩进
    4: (BODY_PT, CN_FONT,  False, False, 2, 0),                # 子项：四号宋体不加粗缩进
}


# ---------------------------------------------------------------- 底层工具
def set_run_font(run, size=BODY_PT, bold=False, cn=CN_FONT, en=EN_FONT):
    """西文与中文各设一套字体，中文走 w:eastAsia，否则 Word 里会回退成宋体外的字体。"""
    run.font.name = en
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rf = rpr.get_or_add_rFonts()
    rf.set(qn("w:ascii"), en)
    rf.set(qn("w:hAnsi"), en)
    rf.set(qn("w:eastAsia"), cn)


def fmt_para(p, align=None, indent_chars=0, before=ZERO, after=ZERO):
    """段落统一口径：固定 21 磅行距、取消孤行控制、左右缩进 0、段前段后、首行缩进字符数。"""
    pf = p.paragraph_format
    pf.space_before = before
    pf.space_after = after
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(LINE_PT)
    pf.widow_control = False
    pf.left_indent = Pt(0)
    pf.right_indent = Pt(0)
    if align is not None:
        p.alignment = align
    if indent_chars:
        ppr = p._p.get_or_add_pPr()
        ind = ppr.find(qn("w:ind"))
        if ind is None:
            ind = ppr.makeelement(qn("w:ind"), {})
            ppr.append(ind)
        # firstLineChars 以 1/100 字符为单位；firstLine 再给一个 twips 兜底，
        # 兼容不认 firstLineChars 的老版本 WPS。
        ind.set(qn("w:firstLineChars"), str(int(indent_chars * 100)))
        ind.set(qn("w:firstLine"), str(int(BODY_PT * 20 * indent_chars)))


def apply_page(doc):
    """页面：A4 + 四边 20mm。页码不生成（本项目从不写页眉页脚）。"""
    for sec in doc.sections:
        sec.page_width = Mm(PAGE_W_MM)
        sec.page_height = Mm(PAGE_H_MM)
        sec.top_margin = Mm(MARGIN_MM)
        sec.bottom_margin = Mm(MARGIN_MM)
        sec.left_margin = Mm(MARGIN_MM)
        sec.right_margin = Mm(MARGIN_MM)
        # 页眉页脚距离与页边距对齐，避免默认模板给正文让出多余空间
        try:
            sec.header_distance = Mm(MARGIN_MM)
            sec.footer_distance = Mm(MARGIN_MM)
        except Exception:
            pass


def apply_styles(doc):
    """Normal 与 Heading 1..4 样式改成本项目口径。

    保留 Heading 样式本身（导航窗格/自动目录仍可用），只把字体、字号、
    对齐、缩进、段间距覆盖掉——Word 默认 Heading 是蓝色西文字体，中文公文里很违和。
    """
    normal = doc.styles["Normal"]
    normal.font.name = EN_FONT
    normal.font.size = Pt(BODY_PT)
    try:
        rf = normal.element.get_or_add_rPr().get_or_add_rFonts()
        rf.set(qn("w:ascii"), EN_FONT)
        rf.set(qn("w:hAnsi"), EN_FONT)
        rf.set(qn("w:eastAsia"), CN_FONT)
    except Exception:
        pass

    for lv, (size, cn, bold, center, indent, before) in HEADING_SPEC.items():
        try:
            hs = doc.styles["Heading %d" % lv]
        except KeyError:
            continue
        hs.font.name = EN_FONT
        hs.font.size = Pt(size)
        hs.font.bold = bold
        hs.font.color.rgb = RGBColor(0, 0, 0)
        try:
            rf = hs.element.get_or_add_rPr().get_or_add_rFonts()
            rf.set(qn("w:ascii"), EN_FONT)
            rf.set(qn("w:hAnsi"), EN_FONT)
            rf.set(qn("w:eastAsia"), cn)
            pf = hs.paragraph_format
            pf.space_before = Pt(before)
            pf.space_after = Pt(0)
            pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
            pf.line_spacing = Pt(LINE_PT)
            pf.first_line_indent = Pt(0)
            pf.left_indent = Pt(0)
            pf.right_indent = Pt(0)
            pf.alignment = (WD_ALIGN_PARAGRAPH.CENTER if center
                            else WD_ALIGN_PARAGRAPH.LEFT)
        except Exception:
            pass


def add_heading(doc, text, level):
    """按等级写标题：样式给导航用，run 上再显式落一遍字体，免得继承模板原值。"""
    level = max(1, min(4, int(level or 1)))
    size, cn, bold, center, indent, before = HEADING_SPEC[level]
    p = doc.add_paragraph(style="Heading %d" % level)
    fmt_para(p, WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT,
             indent_chars=indent, before=Pt(before), after=ZERO)
    set_run_font(p.add_run(text), size, bold, cn=cn)
    return p


def body_lines(text):
    """正文文本按"段"拆开：里面的换行是用户在工作台按的回车。

    两件事必须一起做：
      1) 每行单独成段——不然 Word 里只是段内换行（w:br），回车后的那行会顶格，
         看着就是"回车后不会自动缩进两字"；
      2) 去掉行首空白——工作台给新行垫了两个全角空格做视觉缩进，原样写进 run
         会在样式缩进之上再顶两格，变成四字。
    """
    out = []
    for line in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.strip(" \t\u3000\u00a0")
        if line:
            out.append(line)
    return out


def add_body(doc, text):
    """正文：四号宋体、两端对齐、首行缩进 2 字符、段前段后 0。

    一段文本里若有换行，按多段写，每段都吃同一套首行缩进（见 body_lines）。
    """
    p = None
    for line in body_lines(text) or [""]:
        p = doc.add_paragraph()
        fmt_para(p, WD_ALIGN_PARAGRAPH.JUSTIFY, indent_chars=2)
        set_run_font(p.add_run(line), BODY_PT, False)
    return p


def add_caption(doc, text):
    """图注/表题：四号居中，字体与正文一致。"""
    p = doc.add_paragraph()
    fmt_para(p, WD_ALIGN_PARAGRAPH.CENTER)
    set_run_font(p.add_run(text), BODY_PT, False)
    return p


def style_table(tbl, header_rows=1):
    """表格：Table Grid 框线、无底纹、表内小四居中；前 header_rows 行加粗当表头。

    快档无独立表头元数据，调用方传 1 表示"首行即表头"；高精度档按
    content.json 是否给了 header 传 1 或 0。
    """
    tbl.style = "Table Grid"
    for ri, row in enumerate(tbl.rows):
        for cell in row.cells:
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            for p in cell.paragraphs:
                fmt_para(p, WD_ALIGN_PARAGRAPH.CENTER)
                bold = ri < header_rows
                for r in p.runs:          # 空单元格不补空 run，段落标记沿用样式即可
                    set_run_font(r, TABLE_PT, bold)
    return tbl
