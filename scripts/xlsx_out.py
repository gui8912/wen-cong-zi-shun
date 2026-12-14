# -*- coding: utf-8 -*-
"""表格导出 .xlsx —— 不引第三方库，直接写 OOXML。

为什么不装 openpyxl
-------------------
本项目对外的承诺是"普通笔记本拉下来就能跑"，而 xlsx 本身只是一包 zip + 几份 XML。
为了一个下载按钮多拉一个依赖不划算，何况自己写能顺手解决两个真问题：

1. **长编号必须保持文本**。备案号、注册证号、13 位流水号一旦被 Excel 当数字，
   会变成 4.50902E+12 或把前导 0 吃掉——对公文台账这是数据损坏，不是显示问题。
   这里只在"短、无前导 0、纯数字"时才写成数值（数量、页码、金额），其余一律文本。
2. **首行冻结 + 自动筛选 + 列宽按内容估算**，打开即可用，不用再手工调格式。
"""
import os
import re
import zipfile
from typing import Dict, List, Sequence
from xml.sax.saxutils import escape

# XML 1.0 不允许的控制字符：留着会让 Excel 直接报"文件损坏"
_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_NAME_BAD = re.compile(r"[\[\]:*?/\\]")
_NUM = re.compile(r"^-?\d{1,11}(\.\d{1,6})?$")


def _clean(text) -> str:
    return escape(_ILLEGAL.sub("", str(text if text is not None else "")))


def _col(n: int) -> str:
    """1 -> A, 27 -> AA"""
    s = ""
    while n > 0:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def _num_or_text(val: str):
    """返回 (是否数值, 规范化后的串)。短数字才当数字，长编号一律文本。"""
    s = (val or "").strip()
    if not s or s[0] == "0" or s.startswith("-0"):
        return False, s
    if _NUM.match(s) and len(s.replace("-", "").replace(".", "")) <= 11:
        return True, s
    return False, s


def _cell(ref: str, val: str, bold: bool) -> str:
    is_num, s = _num_or_text(val)
    style = ' s="1"' if bold else ""
    if is_num:
        return f'<c r="{ref}"{style}><v>{s}</v></c>'
    if not s:
        return ""
    return f'<c r="{ref}" t="inlineStr"{style}><is><t xml:space="preserve">{_clean(s)}</t></is></c>'


def _width(val: str) -> float:
    """中文按 2 个字符宽估算，够用且不用量字体。"""
    w = 0.0
    for ch in str(val or ""):
        w += 2.0 if ord(ch) > 0x2E80 else 1.0
    return w


def _sheet_name(idx: int, prefix: str, page) -> str:
    name = f"{prefix}{idx}"
    if page:
        name = f"{name}·第{page}页"
    name = _NAME_BAD.sub("", name).strip() or f"{prefix}{idx}"
    return name[:31]


def _sheet_xml(rows: Sequence[Sequence[str]]) -> str:
    ncol = max([len(r) for r in rows] + [1])
    widths = [0.0] * ncol
    for r in rows:
        for i, v in enumerate(r):
            widths[i] = max(widths[i], _width(v))
    cols = "".join(
        f'<col min="{i+1}" max="{i+1}" width="{min(48.0, max(6.0, w * 1.15 + 2)):.1f}" customWidth="1"/>'
        for i, w in enumerate(widths))
    body = []
    for ri, row in enumerate(rows, start=1):
        cells = "".join(_cell(f"{_col(ci)}{ri}", v, bold=(ri == 1))
                        for ci, v in enumerate(row, start=1))
        body.append(f'<row r="{ri}">{cells}</row>')
    last = f"{_col(ncol)}{max(1, len(rows))}"
    view = ('<sheetViews><sheetView workbookViewId="0">'
            '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
            '</sheetView></sheetViews>') if len(rows) > 1 else ""
    flt = f'<autoFilter ref="A1:{last}"/>' if len(rows) > 1 and ncol > 1 else ""
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<dimension ref="A1:{last}"/>{view}'
            '<sheetFormatPr defaultRowHeight="16"/>'
            f'<cols>{cols}</cols><sheetData>{"".join(body)}</sheetData>{flt}</worksheet>')


_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
    '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
    '{sheets}</Types>')

_ROOT_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
    '</Relationships>')

_STYLES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
    '<fonts count="2">'
    '<font><sz val="11"/><color theme="1"/><name val="\u5b8b\u4f53"/><charset val="134"/></font>'
    '<font><b/><sz val="11"/><color theme="1"/><name val="\u5b8b\u4f53"/><charset val="134"/></font>'
    '</fonts>'
    '<fills count="2"><fill><patternFill patternType="none"/></fill>'
    '<fill><patternFill patternType="gray125"/></fill></fills>'
    '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
    '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
    '<cellXfs count="2">'
    '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
    '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
    '</cellXfs>'
    '<cellStyles count="1"><cellStyle name="\u5e38\u89c4" xfId="0" builtinId="0"/></cellStyles>'
    '</styleSheet>')


def write_xlsx(tables: Sequence[Dict], out_path: str, prefix: str = "表") -> str:
    """tables: [{"rows": [[...]], "page": 1}, ...] -> 一张表一个 sheet。"""
    sheets = [t for t in tables if t.get("rows")]
    if not sheets:
        raise ValueError("没有可导出的表格")
    names, used = [], set()
    for i, t in enumerate(sheets, start=1):
        nm = _sheet_name(i, prefix, t.get("page"))
        base, k = nm, 2
        while nm in used:
            suffix = f"({k})"
            nm = base[:31 - len(suffix)] + suffix
            k += 1
        used.add(nm)
        names.append(nm)

    overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for i in range(1, len(sheets) + 1))
    sheet_tags = "".join(
        f'<sheet name="{_clean(nm)}" sheetId="{i}" r:id="rId{i}"/>'
        for i, nm in enumerate(names, start=1))
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets>{sheet_tags}</sheets></workbook>')
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheets) + 1))
        + f'<Relationship Id="rId{len(sheets) + 1}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
        '</Relationships>')

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _CONTENT_TYPES.format(sheets=overrides))
        z.writestr("_rels/.rels", _ROOT_RELS)
        z.writestr("xl/workbook.xml", workbook)
        z.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        z.writestr("xl/styles.xml", _STYLES)
        for i, t in enumerate(sheets, start=1):
            z.writestr(f"xl/worksheets/sheet{i}.xml", _sheet_xml(t["rows"]))
    return out_path


def count_rows(tables: Sequence[Dict]) -> int:
    return sum(len(t.get("rows") or []) for t in tables)
