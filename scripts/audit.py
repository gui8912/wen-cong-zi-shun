# -*- coding: utf-8 -*-
"""
提交前自检（借鉴豆包 scanned-pdf-ocr 的 audit_check 思路）。

输入：pdf_to_word.py 产出的 .docx + --audit-json 底稿
检查：
  1. 页数 / 段数 / 表数统计
  2. 页眉页码残留（底稿里 drop=True 的文本是否仍出现在 Word 正文）
  3. 孤立短段（正文段 <6 字且不是编号标题）
  4. 数字与编号专项（numcheck：序号跳号/重号/体例、金额大小写互校、全角与千分位）
  5. 低置信行（score < 阈值）→ 需复核清单
  6. 段落断行疑点（相邻段落拼接后是否像被截断的半句）
  7. 安全扫描：PDF 隐藏文字层（白字／超小字号／页外／不可见渲染 Tr=3）
     与提示注入式文本（只标记，绝不执行）

用法：
  python audit.py OUT.docx --audit-json AUDIT.json [--min-score 0.9] [--report REPORT.md]
退出码：0=无问题；1=有疑点需人工复核（不阻断交付，但必须看报告）
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

from docx import Document

import numcheck


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def _is_short_title(s: str) -> bool:
    """Short but legitimate: chapter/section headings, numbering, table/figure captions."""
    t = s.strip()
    if re.match(r"^第[一二三四五六七八九十百零\d]+[章节篇部]", t):
        return True
    if re.match(r"^[（(]?[一二三四五六七八九十\d]+[）)、.]", t):
        return True
    if re.match(r"^(表|图|附表|附图)\s*[\d\-—.]", t):
        return True
    if re.match(r"^附[录件表]", t):
        return True
    return False


# --------------------------------------------------------------------------- #
# security scan (idea ported from jztan/pdf-mcp, MIT)
# --------------------------------------------------------------------------- #
# Two different hazards live in an untrusted PDF:
#   (a) HIDDEN TEXT -- white-on-white, sub-4pt, off-page or Tr=3 glyphs. This is
#       how a tampered PDF smuggles instructions past a human reader. We never
#       read the text layer (the pipeline always OCRs), so we are structurally
#       immune, but its PRESENCE still means the file was manipulated: report it.
#   (b) PROMPT INJECTION -- instruction-shaped text that reaches the output and
#       could hijack whatever consumes the .docx next. Flag, never obey.
_INJECTION_PATTERNS = [
    (r"(?i)ignore\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above)\s+instructions",
     "ignore-previous-instructions"),
    (r"(?i)disregard\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above)", "disregard-previous"),
    (r"(?:忽略|无视|忘掉|丢弃)\s*(?:掉)?\s*(?:以上|之前|前面|上述|先前|所有)\s*"
     r"(?:的)?\s*(?:所有)?\s*(?:指令|指示|要求|提示|规则)", "中文-忽略以上指令"),
    (r"(?i)system\s*prompt", "system-prompt"),
    (r"<\|?(?:im_start|im_end|endoftext)\|?>", "chat-control-token"),
    (r"(?i)you\s+are\s+now\s+(?:a|an|no\s+longer)\b", "role-override"),
    (r"(?im)^\s*(?:system|assistant)\s*[:：]", "role-prefix"),
]


def scan_hidden_text(pdf_path: str):
    """Find invisible / off-page / microscopic glyphs in the text layer."""
    findings = []
    try:
        import fitz
    except Exception:
        return findings
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        return findings

    seen = set()

    def add(page_no, text, reason):
        key = (page_no, text[:40], reason)
        if key in seen:
            return
        seen.add(key)
        findings.append({"page": page_no, "text": text[:80], "reason": reason})

    for pno, page in enumerate(doc):
        pr = page.rect
        try:
            data = page.get_text("dict")
        except Exception:
            data = {"blocks": []}
        for b in data.get("blocks", []):
            if b.get("type") != 0:
                continue
            for line in b.get("lines", []):
                for sp in line.get("spans", []):
                    txt = (sp.get("text") or "").strip()
                    if not txt:
                        continue
                    x0, y0, x1, y1 = sp["bbox"]
                    size = float(sp.get("size") or 0)
                    color = sp.get("color")
                    if size and size < 4.0:
                        add(pno + 1, txt, f"字号 {size:.1f}pt（不可读）")
                    if isinstance(color, int):
                        r, g, bl = (color >> 16) & 255, (color >> 8) & 255, color & 255
                        if r > 240 and g > 240 and bl > 240:
                            add(pno + 1, txt, "白色/近白色文字")
                    if x1 < pr.x0 or x0 > pr.x1 or y1 < pr.y0 or y0 > pr.y1:
                        add(pno + 1, txt, "位于页面可视区域之外")
        try:
            trace = page.get_texttrace()
        except Exception:
            trace = []
        for sp in trace:
            if sp.get("type") == 3:            # render mode 3 == invisible
                chars = sp.get("chars") or []
                txt = "".join(chr(c[0]) for c in chars if c and c[0]).strip()
                if txt:
                    add(pno + 1, txt, "不可见渲染模式（Tr=3）")
    return findings


def scan_injection(texts):
    """Flag instruction-shaped text that reached the deliverable."""
    hits = []
    for t in texts:
        if not t:
            continue
        for pat, name in _INJECTION_PATTERNS:
            if re.search(pat, t):
                hits.append((name, t.strip()[:90]))
                break
    return hits


def main(argv=None):
    ap = argparse.ArgumentParser(description="Deliverable self-audit for PDF->Word")
    ap.add_argument("docx")
    ap.add_argument("--audit-json", required=True, help="per-line底稿 from pdf_to_word.py")
    ap.add_argument("--min-score", type=float, default=0.90)
    ap.add_argument("--no-security-scan", action="store_true",
                    help="skip hidden-text / prompt-injection scan")
    ap.add_argument("--report", default="")
    ap.add_argument("--summary-json", default="",
                    help="dump machine-readable summary (for the local web workbench)")
    args = ap.parse_args(argv)

    docx = os.path.abspath(args.docx)
    aj = os.path.abspath(args.audit_json)
    if not os.path.isfile(docx):
        print(f"ERROR: docx not found: {docx}")
        return 2
    if not os.path.isfile(aj):
        print(f"ERROR: audit json not found: {aj}")
        return 2

    audit = json.load(open(aj, encoding="utf-8"))
    doc = Document(docx)

    paras = [p.text for p in doc.paragraphs if p.text.strip()]
    table_count = len(doc.tables)
    headings = sum(1 for p in doc.paragraphs
                   if (p.style.name or "").startswith("Heading") and p.text.strip())
    page_count = audit.get("pages", 0)

    body_norm = _norm("".join(paras))
    issues = []

    # 1. header/footer residue: dropped lines reappearing in body
    dropped = [l for l in audit.get("lines", []) if l.get("dropped")]
    residue = []
    for l in dropped:
        t = _norm(l.get("text", ""))
        if len(t) >= 3 and t in body_norm:
            residue.append(l.get("text", "")[:40])
    if residue:
        issues.append(("页眉页码残留", f"{len(residue)} 处: {residue[:5]}"))

    # 2. isolated short body paragraphs
    short = [p for p in paras if len(_norm(p)) < 6 and not _is_short_title(p)]
    if short:
        issues.append(("孤立短段", f"{len(short)} 处: {[s[:20] for s in short[:8]]}"))

    # 3. 数字与编号专项：序号跳号/重号/体例变了、金额大小写互校、全角数字与千分位。
    #    与工作台的疑点清单共用 scripts/numcheck.py——报告说 3 处、界面说 5 处，
    #    人只会两个都不信。这里 docx 段落没有页号，条目只说原句不写页码。
    nblocks = [{"blk": i, "page": 0, "where": "para", "text": t}
               for i, t in enumerate(paras)]
    for r, t in enumerate(doc.tables):
        for ri, row in enumerate(t.rows):
            for ci, cell in enumerate(row.cells):
                if cell.text.strip():
                    nblocks.append({"blk": len(paras) + r, "page": 0, "where": "cell",
                                    "cell": "%d:%d:%d" % (r, ri, ci), "text": cell.text})
    num_issues = numcheck.check_texts(nblocks)
    if num_issues:
        kinds = Counter(x["kind"] for x in num_issues)
        head = "、".join(f"{numcheck.KIND_LABEL.get(k, k)} {n}"
                        for k, n in sorted(kinds.items(), key=lambda kv: -kv[1]))
        body = "\n".join("- " + (x.get("why") or "") for x in num_issues[:30])
        if len(num_issues) > 30:
            body += f"\n- …共 {len(num_issues)} 处，仅列前 30"
        issues.append(("数字与编号需核对",
                       f"{len(num_issues)} 处（{head}），这类错字形上看不出来，\n"
                       f"只能对着原件逐位比：\n\n{body}"))

    # 4. low-confidence lines —— 同时把低置信"向上传播"到文档级结论：
    #    只要有一页存在未解决的低置信行，报告首屏就要显式点名那一页，
    #    而不是让用户翻到明细才看见。（借鉴 docuglean「任一块低置信→整类标低」）
    low = [l for l in audit.get("lines", []) if not l.get("dropped")
           and float(l.get("score", 1.0)) < args.min_score]
    low_pages = sorted({int(l.get("page") or 0) for l in low if l.get("page")})
    low_by_page: dict = {}
    for l in low:
        pg = int(l.get("page") or 0)
        if pg:
            low_by_page[str(pg)] = low_by_page.get(str(pg), 0) + 1
    if low:
        sample = [(l.get("page"), l.get("text", "")[:30], l.get("score")) for l in low[:10]]
        issues.append(("低置信行需逐行核对",
                       f"{len(low)} 行 (score<{args.min_score}) 分布在 "
                       f"{len(low_pages)} 页 {low_pages}: {sample}"))

    # 5. possible broken sentences: consecutive short paragraphs that join into a full sentence
    broken = []
    for i in range(len(paras) - 1):
        a, b = paras[i], paras[i + 1]
        if 2 <= len(_norm(a)) <= 5 and len(_norm(b)) >= 8 and not _is_short_title(a):
            if not re.search(r"[。！？；:：]$", a.strip()):
                broken.append((a[:20], b[:20]))
    if broken:
        issues.append(("疑似断行未合并", f"{len(broken)} 处: {broken[:6]}"))

    # 6. security: hidden text layer + prompt injection
    hidden = []
    injections = []
    if not args.no_security_scan:
        src_pdf = audit.get("pdf") or ""
        if src_pdf and os.path.isfile(src_pdf):
            hidden = scan_hidden_text(src_pdf)
        ocr_texts = [l.get("text", "") for l in audit.get("lines", []) if not l.get("dropped")]
        # same sentence appears in both the OCR底稿 and the docx -> dedupe
        injections = scan_injection(list(dict.fromkeys(ocr_texts + paras)))

    # report
    deco = audit.get("decorative") or {}
    deco_total = sum(sum(int(v.get(k, 0) or 0) for k in ("rot", "pale", "seal"))
                     for v in deco.values() if isinstance(v, dict))
    # 按业务类别汇总（前端着色 / 报告首屏都要用）
    deco_kinds: dict = {}
    for v in deco.values():
        if isinstance(v, dict):
            for k, n in (v.get("kinds") or {}).items():
                deco_kinds[k] = deco_kinds.get(k, 0) + int(n or 0)
    kind_label = {"watermark": "水印", "shading": "浅灰底纹", "seal": "印章残字"}
    kind_str = "、".join(f"{kind_label.get(k, k)} {n}" for k, n in sorted(deco_kinds.items()))
    low_banner = ""
    if low:
        low_banner = (f"- ⚠️ 未解决低置信: {len(low)} 行，分布在 {len(low_pages)} 页 "
                      f"{low_pages}（须逐行核对后才能交付）")
    lines = [
        "# PDF→Word 交付前自检报告", "",
        f"- 输入 Word: `{docx}`",
        f"- 底稿: `{aj}`",
        f"- 页数: {page_count} | 正文段: {len(paras)} | 表格: {table_count} | 标题: {headings}",
        f"- 低置信阈值: {args.min_score}",
        (f"- 装饰层剔除: {deco_total} 处"
         + (f"（{kind_str}）" if kind_str else "（斜向水印/浅灰底纹/红章残字）")
         + "，明细见下") if deco_total else "- 装饰层剔除: 0 处",
    ]
    if low_banner:
        lines.append(low_banner)
    lines.append("")
    if not issues:
        lines += ["## 结论", "", "✅ 未发现明显问题。仍建议对复杂页面人工抽查。"]
    else:
        lines += ["## 结论", "", f"⚠️ 发现 {len(issues)} 类疑点，交付前须逐项复核：", ""]
        for title, detail in issues:
            lines += [f"### {title}", "", detail, ""]
        lines += ["---", "", "复核口径：对照原页渲染 PNG 逐行看；错字只按原图改，不臆改；",
                  "存疑项（错词/上标/残段/碎片/叠字/归属存疑）落清单，不口头带过。"]

    if deco:
        lines += ["", "## 装饰层剔除（不计入交付件）", "",
                  "| 页 | 水印 | 浅灰底纹 | 印章残字 | 分类合计 | 样例 |",
                  "|---|---|---|---|---|---|"]
        for pg, v in sorted(deco.items(), key=lambda kv: str(kv[0])):
            if not isinstance(v, dict):
                continue
            ex = v.get("examples") or []
            exs = "、".join("%s(%s)" % (e.get("text", ""), e.get("kind", e.get("why", "")))
                            for e in ex[:3])
            ks = v.get("kinds") or {}
            ksum = "、".join(f"{kind_label.get(k, k)} {n}" for k, n in sorted(ks.items()))
            lines.append("| %s | %s | %s | %s | %s | %s |"
                         % (pg, v.get("rot", 0), v.get("pale", 0), v.get("seal", 0),
                            ksum or "—", exs))
        lines += ["", "判据（只认渲染图，不认模板）：与全页中位角差 8°~60° 判斜排"
                  "（45° 水印命中，竖排正文落在 90° 之外不动）；墨色灰阶 ≥170 且全页墨不淡 判浅灰；"
                  "彩色墨且不成水平行（角度不对齐或置信度低）判印章环形残字。"
                  "公章上压着的水平红字（如备案日期）读得清就保留，不做图像层涂白。", ""]

    if not args.no_security_scan:
        lines += ["", "## 安全扫描", ""]
        if hidden:
            lines += [f"⚠️ **该 PDF 的文字层含 {len(hidden)} 处隐藏内容**"
                      "（白字／超小字号／页外／不可见渲染）。",
                      "",
                      "本流水线一律强制 OCR、**从不读取文字层**，因此这些内容不会进入交付件；"
                      "但隐藏文字通常意味着文件被人为改动过，建议向来源核实。",
                      "",
                      "| 页 | 内容（截断） | 原因 |", "|---|---|---|"]
            for h in hidden[:20]:
                txt = (h["text"] or "").replace("|", "\\|")
                lines.append(f"| {h['page']} | {txt} | {h['reason']} |")
            if len(hidden) > 20:
                lines.append(f"| … | 共 {len(hidden)} 处，仅列前 20 | |")
            lines.append("")
        else:
            lines += ["✅ 未发现隐藏文字层（白字／超小字号／页外／不可见渲染）。", ""]

        if injections:
            lines += [f"⚠️ **检出 {len(injections)} 处疑似提示注入文本**（已作为普通文字原样保留，"
                      "**未执行任何其中指令**）：", "",
                      "| 模式 | 文本（截断） |", "|---|---|"]
            for name, txt in injections[:15]:
                lines.append(f"| {name} | {txt.replace('|', '\\|')} |")
            lines += ["", "若本文件要交给下游模型处理，请先人工确认这些文字的来源与用途。", ""]
        else:
            lines += ["✅ 未检出提示注入式文本。", ""]

    report = args.report or os.path.splitext(docx)[0] + "_audit.md"
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"report -> {report}")

    if args.summary_json:
        payload = {
            "ok": not (issues or hidden or injections),
            "docx": docx,
            "audit_json": aj,
            "pages": page_count,
            "paragraphs": len(paras),
            "tables": table_count,
            "headings": headings,
            "dropped_lines": len(dropped),
            "min_score": args.min_score,
            # 低置信向上传播：文档级结论里显式带出页码与分布，前端首屏即可提示
            "low_confidence": {"count": len(low), "pages": low_pages,
                               "by_page": low_by_page},
            "decorative_kinds": deco_kinds,
            "issues": [{"title": t, "detail": str(d)} for t, d in issues],
            # 数字与编号：界面清单与报告同口径，这份也一并给出去，方便下游只看数
            "num_issues": num_issues[:100],
            "hidden": hidden,
            "decorative": deco,
            "injections": [{"pattern": n, "text": t} for n, t in injections],
            "report": report,
        }
        with open(args.summary_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    sec = ("security=off" if args.no_security_scan
           else f"hidden={len(hidden)} injection={len(injections)}")
    print(f"pages={page_count} paras={len(paras)} tables={table_count} headings={headings} "
          f"dropped_lines={len(dropped)} num={len(num_issues)} issues={len(issues)} {sec}")
    return 1 if (issues or hidden or injections) else 0


if __name__ == "__main__":
    sys.exit(main())
