# -*- coding: utf-8 -*-
"""可复现的规则级回归（不跑 OCR，普通笔记本装好 requirements 即可执行）。

    python tests/test_rules.py
    python -m unittest discover -s tests -v

覆盖 1.3.0 的 4 个修复点、跨页断行两处边界、定稿版式、
结果级缓存签名与模型目录解析。每条断言都对应一次真实缺陷或声称功能。
"""
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "app"))

import docx
import numpy as np

import deco_filter
import deskew
import docx_style
import md_out
import layout_profile
import numcheck
import orient
import page_quality
import page_limits
import para_rules
import pdf_to_word as P


def line(text, x0, y0, x1, y1, page=0, col=0, score=0.99):
    return P.Line(page, text, x0, y0, x1, y1, score=score, col=col)


class TestFixes13(unittest.TestCase):
    def test_elevated_heading_graded(self):
        """修复点 1：页首大字号 elevated 块必须拿到 Heading 1。"""
        b = P.Block(0, "para", "第一章 总则", h=80.0, elevated=True)
        P._grade_headings([b], 40.0)
        self.assertEqual(b.level, 1)

    def test_pitch_fallback_uses_median(self):
        """修复点 2：少行页行距用观测中位数，不是 行高×1.222。"""
        ls = [line("第%d行文字内容" % i, 200, 100 + i * 80, 2000, 140 + i * 80)
              for i in range(6)]
        self.assertAlmostEqual(P._page_typography(ls, 40.0)[0]["pitch"], 80.0)

    def test_sparse_ink_not_taken_as_shading(self):
        """修复点 3：笔画稀疏短行的墨色不能取到白纸 255。"""
        img = np.full((60, 400, 3), 255.0, dtype=np.float32)
        for k in range(30):
            img[20:24, 10 + k * 12:14 + k * 12] = 30.0
        ink = deco_filter.ink_profile(img, [(0, 0), (400, 0), (400, 60), (0, 60)])
        self.assertIsNotNone(ink)
        self.assertLess(ink["gray"], 100.0)

    def test_merge_two_passes_rescues_vertical_neighbour(self):
        """修复点 4（1.3.0 未申报的夹带改动）：同列不同高的行不该被判"已覆盖"。"""
        old = [line("备案日期：2023年02月", 100, 100, 900, 150),
               line("4509024135461", 100, 400, 900, 450)]
        new = [line("备案日期：2023年02月", 100, 100, 900, 150)]
        out, _, _ = P._merge_two_passes(old, new, [], [])
        self.assertIn("4509024135461", [l.text for l in out])

    def test_join_parts_and_cjk_spaces(self):
        self.assertEqual(para_rules.join_parts(["The quick brown", "fox jumps"]),
                         "The quick brown fox jumps")
        self.assertEqual(para_rules.join_parts(["本机 OCR 不采信文字层", "逐页渲染后重新识别"]),
                         "本机 OCR 不采信文字层逐页渲染后重新识别")
        self.assertEqual(para_rules.clean_cjk_spaces("第一章 总 则"), "第一章 总则")

    def test_cjk_spaces_guard_no_collision(self):
        """旧占位符 \\x00%d\\x00 会与含 NUL 的极端文本碰撞；新哨兵不留在输出里。"""
        s = "第一章 总 则\x000\x00附加 文 字"
        self.assertEqual(para_rules.clean_cjk_spaces(s), "第一章 总则\x000\x00附加文字")
        self.assertNotIn("\ue000", para_rules.clean_cjk_spaces(s))
        self.assertEqual(para_rules.clean_cjk_spaces("第一章 总 则 第十二条 适用 范围"),
                         "第一章 总则 第十二条 适用范围")

    def test_right_edge_map_no_page_fallback(self):
        """版心右边界只按 (页, 栏) 出，不残留取第一栏值的页级回退键。"""
        ls = [line("甲", 100, 100, 1100, 145), line("乙", 100, 180, 1100, 225)]
        m = P._right_edge_map(ls)
        self.assertTrue(all(isinstance(k, tuple) and len(k) == 2 for k in m))
        self.assertIn((0, 0), m)


class TestParagraphRules(unittest.TestCase):
    def test_cross_page_continuation(self):
        """声称功能：上行顶满、下行不缩进、无终止标点 -> 跨页续段。"""
        a = line("本办法适用于本自治区行政区域内医疗器械网络销售的监督管理活动以及相关的",
                 200, 3200, 2200, 3245, page=0)
        b = line("日常检查与违法行为查处工作由设区的市级以上市场监督管理部门负责组织实施",
                 200, 100, 2200, 145, page=1)
        self.assertEqual(len(P.lines_to_paragraphs([a, b], 45.0)), 1)

    def test_cross_page_same_y_does_not_force_merge(self):
        """回归防护：different pages 不能因 y0 相同被"同一视觉行"强制并段。"""
        a = line("第一页只有这一行正文内容以句号收尾。", 200, 100, 1800, 145, page=0)
        b = line("第二页开头这一行正文内容同样没有标点", 200, 100, 1800, 145, page=1)
        self.assertEqual(len(P.lines_to_paragraphs([a, b], 45.0)), 2)

    def test_strong_end_breaks(self):
        a = line("本段到此结束。", 200, 100, 1800, 145)
        b = line("另一段从这里开始", 200, 180, 1800, 225)
        self.assertFalse(para_rules.should_merge(a, b, True, prev_ragged=1.0))


class TestDocxStyle(unittest.TestCase):
    def _tmp(self, name):
        return os.path.join(tempfile.gettempdir(), "wczs_test_%s_%d.docx" % (name, os.getpid()))

    def test_body_and_page(self):
        p = self._tmp("body")
        P.write_docx([P.Block(0, "para", "这是一段用于检查版式的正文文字。")], p)
        d = docx.Document(p)
        pf = d.paragraphs[0].paragraph_format
        self.assertAlmostEqual(d.sections[0].left_margin.mm, 20.0, places=1)
        self.assertAlmostEqual(d.sections[0].page_width.mm, 210.0, places=1)
        self.assertEqual(d.paragraphs[0].runs[0].font.size.pt, 14.0)
        self.assertEqual(pf.line_spacing.pt, 21.0)
        self.assertEqual(d.paragraphs[0]._p.pPr.ind.get(
            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}firstLineChars"), "200")
        os.remove(p)

    def test_table_header_rows(self):
        p = self._tmp("table")
        P.write_docx([P.Block(0, "table", "", rows=[["甲", "乙"], ["丙", "丁"]])], p)
        t = docx.Document(p).tables[0]
        self.assertEqual(t.style.name, "Table Grid")
        self.assertTrue(t.rows[0].cells[0].paragraphs[0].runs[0].font.bold)
        self.assertFalse(t.rows[1].cells[0].paragraphs[0].runs[0].font.bold)
        self.assertEqual(t.rows[0].cells[0].paragraphs[0].runs[0].font.size.pt, 12.0)
        os.remove(p)


class TestMarkdownOutput(unittest.TestCase):
    def _blocks(self):
        return [
            P.Block(0, "para", "第一章 总则", level=1),
            P.Block(0, "para", "第一条 为了规范管理，制定本办法。"),
            P.Block(0, "table", "", rows=[["项目", "值"], ["甲|乙", "第一行\n第二行"]]),
        ]

    def test_heading_paragraph_table(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "a.md")
            P.write_output(self._blocks(), out, "md")
            s = open(out, encoding="utf-8").read()
        self.assertTrue(s.startswith("# 第一章 总则\n"))
        self.assertIn("第一条 为了规范管理，制定本办法。", s)
        self.assertIn("| 项目 | 值 |", s)
        self.assertIn("| --- | --- |", s)
        # 单元格里的竖线必须转义，否则列会被截断
        self.assertIn("甲\\|乙", s)
        self.assertIn("第一行<br>第二行", s)

    def test_figure_uses_relative_path(self):
        with tempfile.TemporaryDirectory() as td:
            img = os.path.join(td, "figures", "p003_f1.png")
            os.makedirs(os.path.dirname(img))
            open(img, "wb").close()
            out = os.path.join(td, "a.md")
            P.write_output([P.Block(0, "figure", page=2, img=img)], out, "md")
            s = open(out, encoding="utf-8").read()
        self.assertIn("![图 p3](figures/p003_f1.png)", s)

    def test_dispatch_default_is_docx(self):
        """默认仍是 Word：不给 --format 时写 .docx，不写 .md。"""
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "a.docx")
            P.write_output([P.Block(0, "para", "正文")], out)
            self.assertTrue(os.path.isfile(out))
            self.assertFalse(os.path.isfile(os.path.join(td, "a.md")))


class TestPasteImages(unittest.TestCase):
    def test_images_become_one_pdf_page_per_image(self):
        """粘贴 N 张截图 -> 一个 N 页 PDF，页面尺寸按 300DPI 还原原始像素。"""
        import fitz
        import img_to_pdf
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for i, (w, h) in enumerate(((600, 400), (900, 300))):
                p = os.path.join(td, f"s{i}.png")
                pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, w, h))
                pix.set_rect(pix.irect, (255, 255, 255))
                pix.save(p)
                paths.append(p)
            out = os.path.join(td, "paste.pdf")
            self.assertEqual(img_to_pdf.build(out, paths), 0)
            with fitz.open(out) as d:
                self.assertEqual(d.page_count, 2)
                self.assertAlmostEqual(d[0].rect.width, 600 / 300 * 72, places=1)
                self.assertAlmostEqual(d[1].rect.height, 300 / 300 * 72, places=1)

    def test_bad_image_is_skipped_not_fatal(self):
        import fitz
        import img_to_pdf
        with tempfile.TemporaryDirectory() as td:
            bad = os.path.join(td, "bad.png")
            with open(bad, "wb") as f:
                f.write(b"not an image")
            out = os.path.join(td, "x.pdf")
            self.assertEqual(img_to_pdf.build(out, [bad]), 2)   # 全坏 -> 明确失败


class TestLanding(unittest.TestCase):
    def test_models_dir_resolution(self):
        """干净机器：无显式权重时返回空串，由 RapidOCR 自动准备，不抛异常。"""
        env = os.environ.pop("PDF2WORD_MODELS_DIR", None)
        try:
            d = P.resolve_models_dir(os.path.join(tempfile.gettempdir(), "no_such_weights_dir_wczs"))
            # 作者本机可能恰好有 D:\OCR\models\PP-OCRv6；那也是合法候选
            self.assertTrue(d == "" or os.path.isdir(d))
            with tempfile.TemporaryDirectory() as td:
                for f in P._PPV6_FILES:
                    open(os.path.join(td, f), "w").close()
                self.assertEqual(P.resolve_models_dir(td), os.path.abspath(td))
        finally:
            if env is not None:
                os.environ["PDF2WORD_MODELS_DIR"] = env

    def test_pdf_pages_falls_back_when_server_lacks_fitz(self):
        """服务台由干净解释器启动时，页数探测要借转换解释器的 pymupdf。"""
        import server
        import fitz
        p = os.path.join(tempfile.gettempdir(), "wczs_pages_%d.pdf" % os.getpid())
        d = fitz.open()
        d.new_page()
        d.save(p)
        d.close()
        saved = sys.modules.get("fitz")
        sys.modules["fitz"] = None          # 让 import fitz 抛 ImportError
        try:
            self.assertEqual(server._pdf_pages(p), 1)
        finally:
            if saved is None:
                sys.modules.pop("fitz", None)
            else:
                sys.modules["fitz"] = saved
            os.remove(p)

    def test_result_cache_signature_tracks_style_module(self):
        """改 docx_style.py 的 mtime 必须让结果级缓存失效。"""
        import server
        target = os.path.join(ROOT, "scripts", "docx_style.py")
        st = os.stat(target)
        s1 = server._cache_signature({})
        os.utime(target, (st.st_atime, st.st_mtime + 10))
        try:
            s2 = server._cache_signature({})
        finally:
            os.utime(target, (st.st_atime, st.st_mtime))
        self.assertNotEqual(s1, s2)

    def test_cache_signature_separates_formats(self):
        """同文件同参数只换输出格式，不能命中对方的缓存。"""
        import server
        self.assertNotEqual(server._cache_signature({"format": "docx"}),
                            server._cache_signature({"format": "md"}))

    def test_cache_signature_separates_deskew_and_xlsx(self):
        """纠偏开关、xlsx 开关都会改变产物，必须进签名。"""
        import server
        base = {"format": "docx"}
        self.assertNotEqual(server._cache_signature(base),
                            server._cache_signature(dict(base, deskew="off")))
        self.assertNotEqual(server._cache_signature(base),
                            server._cache_signature(dict(base, xlsx=False)))


class TestDeskew(unittest.TestCase):
    """歪斜纠偏：估角、同尺寸旋转、守门条件。"""

    @staticmethod
    def _page(angle=0.0):
        """造一页有文本行的图，可选先歪 angle 度。"""
        import cv2
        img = np.full((900, 700, 3), 255, np.uint8)
        for i in range(14):
            y = 90 + i * 52
            cv2.putText(img, "Article one of the regulation text 2026", (60, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
        return deskew.rotate_keep_size(img, angle) if angle else img

    def test_estimate_is_accurate_and_signed(self):
        """真值 +2.0° 的页面，估出的建议角应是 -2.0°（转回来），误差 ≤0.4°。"""
        est = deskew.estimate_skew(self._page(2.0))
        self.assertLess(abs(est + 2.0), 0.4)

    def test_straight_page_is_left_alone(self):
        """本来就平的页面不能被"纠"歪。"""
        self.assertEqual(deskew.estimate_skew(self._page(0.0)), 0.0)

    def test_rotation_keeps_size(self):
        """旋转必须尺寸不变：整套坐标（行框/表框/叠加层）都按这套像素走。"""
        img = self._page(1.5)
        out = deskew.rotate_keep_size(img, -1.5)
        self.assertEqual(out.shape, img.shape)

    def test_mode_switch(self):
        """off 不转；数字强制转；超范围被夹到 6°。"""
        img = self._page(2.0)
        self.assertEqual(deskew.maybe_deskew(img, "off")[1], 0.0)
        self.assertEqual(deskew.maybe_deskew(img, "2.5")[1], 2.5)
        self.assertEqual(deskew.maybe_deskew(img, "9")[1], 6.0)

    def test_blank_page_is_not_rotated(self):
        """空白页没有墨迹，投影法无从判断，必须原样返回。"""
        blank = np.full((600, 500, 3), 255, np.uint8)
        self.assertEqual(deskew.estimate_skew(blank), 0.0)


class TestXlsx(unittest.TestCase):
    """表格导出 xlsx：多表分 sheet、长编号保持文本、表头加粗。"""

    def _write(self, tables):
        import xlsx_out
        d = tempfile.mkdtemp()
        p = os.path.join(d, "t.xlsx")
        xlsx_out.write_xlsx(tables, p)
        return p

    def test_one_sheet_per_table(self):
        import xlsx_out  # noqa: F401
        p = self._write([{"rows": [["a", "b"], ["1", "2"]], "page": 1},
                         {"rows": [["x"], ["y"]], "page": 2}])
        import zipfile
        z = zipfile.ZipFile(p)
        names = [n for n in z.namelist() if n.startswith("xl/worksheets/")]
        self.assertEqual(len(names), 2)

    def test_long_id_stays_text(self):
        """13 位编号写成数值会被 Excel 显示成 4.50902E+12 —— 必须保持文本。"""
        p = self._write([{"rows": [["编号"], ["4509024135461"]], "page": 1}])
        import zipfile
        xml = zipfile.ZipFile(p).read("xl/worksheets/sheet1.xml").decode()
        self.assertIn('t="inlineStr"', xml)
        self.assertIn("4509024135461", xml)
        self.assertNotIn("<v>4509024135461</v>", xml)

    def test_leading_zero_stays_text(self):
        p = self._write([{"rows": [["证号"], ["000123"]], "page": 1}])
        import zipfile
        xml = zipfile.ZipFile(p).read("xl/worksheets/sheet1.xml").decode()
        self.assertIn("000123", xml)
        self.assertNotIn("<v>000123</v>", xml)

    def test_short_number_is_numeric(self):
        """数量/页码这类短数字仍应是数值，方便在 Excel 里求和。"""
        p = self._write([{"rows": [["数量"], ["12"]], "page": 1}])
        import zipfile
        xml = zipfile.ZipFile(p).read("xl/worksheets/sheet1.xml").decode()
        self.assertIn("<v>12</v>", xml)

    def test_sheet_name_is_sanitised(self):
        import xlsx_out
        self.assertEqual(xlsx_out._sheet_name(1, "表", 3), "表1·第3页")
        self.assertNotIn(":", xlsx_out._sheet_name(1, "a:b", 0))


class TestApplyEdits(unittest.TestCase):
    """在线改字：只存差异、按块重印、生成修订记录。"""

    def _blocks(self):
        return [{"kind": "para", "text": "原文第一段", "level": 1, "page": 1},
                {"kind": "para", "text": "原文第二段", "level": 0, "page": 1},
                {"kind": "table", "rows": [["表头", "值"], ["编号", "0001"]], "page": 1}]

    def test_para_and_cell_edits(self):
        import apply_edits as A
        blocks = self._blocks()
        changes = A.apply_edits(blocks, {"paras": {"1": "改后第二段"},
                                         "cells": {"2:1:1": "0002"}})
        self.assertEqual(len(changes), 2)
        self.assertEqual(blocks[1]["text"], "改后第二段")
        self.assertEqual(blocks[2]["rows"][1][1], "0002")

    def test_noop_edit_is_not_logged(self):
        """值没变的"改动"不该进修订记录（否则记录会被灌水）。"""
        import apply_edits as A
        blocks = self._blocks()
        changes = A.apply_edits(blocks, {"paras": {"1": "原文第二段"}, "cells": {}})
        self.assertEqual(changes, [])

    def test_rebuild_keeps_style(self):
        """重建必须还是定稿版式，不能退化成默认 Word 样式。"""
        import apply_edits as A
        raw = self._blocks()
        raw[1]["level"] = 0
        blocks = A.to_blocks(raw)
        d = tempfile.mkdtemp()
        out = os.path.join(d, "o.docx")
        P.write_output(blocks, out, "docx")
        doc = docx.Document(out)
        self.assertEqual(round(doc.sections[0].left_margin.mm), 20)
        self.assertEqual(doc.styles["Normal"].font.size.pt, 14)
        body = [p for p in doc.paragraphs if p.text.strip()]
        self.assertEqual(body[0].style.name, "Heading 1")

    def test_change_log_lists_old_and_new(self):
        import apply_edits as A
        d = tempfile.mkdtemp()
        p = os.path.join(d, "log.md")
        A.write_change_log([("第 2 块", "旧的", "新的")], p)
        txt = open(p, encoding="utf-8").read()
        self.assertIn("旧的", txt)
        self.assertIn("新的", txt)
        self.assertIn("共 **1** 处修订", txt)


class TestEditableFallback(unittest.TestCase):
    """旧任务没有 blocks.json 时，从成稿反解编辑源；页码按底稿对齐。

    这两条对应两次真实"在线改字不可用"：旧任务点开直接 409，
    以及反解出来后所有段都记成第 1 页，导致"右栏读到哪、左栏跟到哪页"失效。
    """

    def _job(self, with_base=True):
        import json
        import types
        d = tempfile.mkdtemp()
        blocks = [P.Block(0, "para", "第一章 总则", level=1, page=0),
                  P.Block(0, "para", "第一页正文甲", level=0, page=0),
                  P.Block(0, "para", "第二页正文丙", level=0, page=1)]
        out = os.path.join(d, "out.docx")
        P.write_output(blocks, out, "docx")
        base = os.path.join(d, "base.json")
        if with_base:
            with open(base, "w", encoding="utf-8") as f:
                json.dump({"paragraphs": [{"page": 1, "text": "第一章 总则"},
                                          {"page": 1, "text": "第一页正文甲"},
                                          {"page": 2, "text": "第二页正文丙"}]},
                          f, ensure_ascii=False)
        return types.SimpleNamespace(docx=out, base=base)

    def test_reverse_pages_follow_base(self):
        import server
        got = server.Handler._blocks_from_docx(None, self._job())
        self.assertEqual([b["page"] for b in got], [1, 1, 2])
        self.assertEqual(got[0]["kind"], "heading")
        self.assertEqual(got[0]["level"], 1)
        self.assertEqual(got[1]["kind"], "para")

    def test_reverse_without_base_still_works(self):
        import server
        got = server.Handler._blocks_from_docx(None, self._job(with_base=False))
        self.assertEqual(len(got), 3)
        self.assertEqual([b["page"] for b in got], [1, 1, 1])

    def test_missing_src_returns_empty(self):
        import types
        import server
        job = types.SimpleNamespace(docx=os.path.join(tempfile.mkdtemp(), "nope.docx"), base="")
        self.assertEqual(server.Handler._blocks_from_docx(None, job), [])


class TestPaperTheme(unittest.TestCase):
    """编辑台底色主题：预置色齐全、可自定义、能记住，且无 JS 时仍退化成纸白。"""

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            cls.html = f.read()

    def test_presets_present(self):
        for k in ('paper', 'dark', 'eye', 'warm', 'custom'):
            self.assertIn('"%s"' % k if k != "custom" else '"custom"', self.html)
        for label in ("纸白", "夜间黑", "护眼绿", "护眼米黄"):
            self.assertIn(label, self.html)

    def test_choice_is_persisted(self):
        self.assertIn('localStorage.setItem("wc.paper"', self.html)
        self.assertIn('localStorage.getItem("wc.paper")', self.html)

    def test_colors_degrade_without_js(self):
        # 每个颜色变量都带兜底值，脚本没跑也不会白底白字
        for name, fallback in (("--pp-bg", "#fbfaf6"), ("--pp-fg", "#17181b"),
                               ("--pp-line", "#b9b9b9"), ("--pp-out", "#0a0d12")):
            self.assertIn("var(%s,%s)" % (name, fallback), self.html)

    def test_paper_fills_to_bottom(self):
        # 右栏纵向 flex + 纸张 flex:1，短文档时不留黑边
        self.assertIn("#rightScroll{padding:0;display:flex;flex-direction:column}", self.html)
        self.assertIn("flex:1 0 auto", self.html)


class TestOcrRegion(unittest.TestCase):
    """框选重识别：坐标是 canonical 300dpi，错一点就圈到隔壁行，必须有回归。"""

    @classmethod
    def setUpClass(cls):
        import ocr_region
        cls.R = ocr_region

    def test_boxes_accept_str_and_list(self):
        a = self.R._parse_boxes("10,20,30,40|5,6,7,8")
        b = self.R._parse_boxes([[10, 20, 30, 40], [5, 6, 7, 8]])
        self.assertEqual(a, b)
        self.assertEqual(a[0], [10.0, 20.0, 30.0, 40.0])

    def test_boxes_normalise_reversed(self):
        # 从左下往右上拖出来的框，坐标是反的，不能直接当宽高用
        self.assertEqual(self.R._parse_boxes("30,40,10,20"), [[10.0, 20.0, 30.0, 40.0]])

    def test_bad_box_raises(self):
        with self.assertRaises(ValueError):
            self.R._parse_boxes("1,2,3")

    def test_lines_sorted_reading_order(self):
        # 同一框里选到两行时，不能因为识别返回顺序就把上下句颠倒
        items = [{"box": [0, 100, 50, 120], "text": "下"},
                 {"box": [0, 10, 50, 30], "text": "上"}]
        self.assertEqual([x["text"] for x in self.R._sort_lines(items)], ["上", "下"])

    def test_missing_file_fails_fast(self):
        r = self.R.run("no/such/file.pdf", 1, [[0, 0, 10, 10]])
        self.assertFalse(r["ok"])
        self.assertIn("不存在", r["error"])

    def test_page_out_of_range_fails_before_engine(self):
        # 页码越界要在加载模型之前就返回，否则一次误点要等两秒
        import fitz
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "one.pdf")
            with fitz.open() as d:
                d.new_page()
                d.save(p)
            calls = []
            old = self.R._engine
            self.R._engine = lambda: calls.append(1)
            try:
                r = self.R.run(p, 9, [[0, 0, 10, 10]])
            finally:
                self.R._engine = old
            self.assertFalse(r["ok"])
            self.assertIn("越界", r["error"])
            self.assertEqual(calls, [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_serve_keeps_stdout_clean(self):
        """常驻模式 stdout 是协议通道：引擎日志/警告混进来就会解析失败。"""
        import io
        import json as J
        old_run, old_engine, old_out, old_in = self.R.run, self.R._engine, self.R._REAL_OUT, sys.stdin
        buf = io.StringIO()
        self.R._engine = lambda: None
        self.R.run = lambda pdf, page, boxes, **kw: {
            "ok": True, "page": page, "items": [{"box": boxes[0], "text": "识别结果"}]}
        self.R._REAL_OUT = buf
        sys.stdin = io.StringIO('{"pdf":"a.pdf","page":1,"boxes":[[1,2,3,4]]}\nnot-json\n')
        try:
            self.R.serve()
        finally:
            self.R.run, self.R._engine, self.R._REAL_OUT, sys.stdin = old_run, old_engine, old_out, old_in
        lines = [l for l in buf.getvalue().splitlines() if l.strip()]
        self.assertEqual(len(lines), 2)
        for l in lines:
            obj = J.loads(l)          # 每一行都必须是能解析的 JSON
            self.assertIn("ok", obj)
        self.assertEqual(J.loads(lines[0])["items"][0]["text"], "识别结果")

    def test_enhance_upscales_small_crop(self):
        img = np.full((24, 200, 3), 255, dtype=np.uint8)
        out, k = self.R._enhance(img, min_h=96)
        self.assertGreater(k, 1.0)
        self.assertGreaterEqual(out.shape[0], 90)
        # 大图不动：放大只解决"字太小"，不是无脑插值
        big = np.full((300, 200, 3), 255, dtype=np.uint8)
        out2, k2 = self.R._enhance(big, min_h=96)
        self.assertEqual((k2, out2.shape), (1.0, big.shape))

    def test_endpoint_requires_base_json(self):
        """没有底稿时框选无从换算坐标，必须当场拒绝，而不是识别出一堆错位文字。"""
        import server

        class FakeH:
            out = None

            def _json(self, obj, code=200):
                self.out = obj
                return obj

            def _err(self, msg, code=400):
                self.out = {"ok": False, "error": msg, "code": code}
                return self.out

        h = FakeH()
        job = type("J", (), {"base": os.path.join(ROOT, "no_such_base.json")})()
        out = server.Handler._ocr_region(h, job, {"page": 1, "boxes": [[0, 0, 10, 10]]})
        self.assertFalse(out["ok"])
        self.assertEqual(out["code"], 409)
        # 空框也要拒
        out2 = server.Handler._ocr_region(h, job, {"page": 1, "boxes": []})
        self.assertFalse(out2["ok"])

    def test_frontend_wiring(self):
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 端点
        self.assertIn("/ocr-region", html)
        # 框的键带页前缀：同一 "l3" 在不同页是两个框
        self.assertIn('function ovKey(page, base) { return "p" + page + ":" + base; }', html)
        # 拖 / 缩放 / 新圈
        for fn in ("function ovOnDown", "function ovOnMove", "function ovOnUp",
                   "function spliceByNeedle", "function findBlockForText", "function ovReocr"):
            self.assertIn(fn, html)
        # [hidden] 必须真的隐藏（.ov-bar/.ov-res 有 display:flex，会盖掉 UA 的规则）
        self.assertIn(".ov-bar[hidden],.ov-res[hidden]{display:none}", html)
        # 每页按自己的宽高比撑开，否则混合尺寸的材料后面几页框会整体错位
        self.assertIn('setProperty("--pg-ar"', html)
        self.assertIn('addEventListener("load"', html)
        # 回车型 = 重识别，Esc 先撤选择
        self.assertIn('e.key === "Enter"', html)
        self.assertIn("ovReocr();", html)

    def test_click_always_answers(self):
        """点「重识别选中」必须有反应。

        线上出过一次"点了没反应"：按钮是 disabled 的（没选中框），点下去既不发请求
        也不弹提示，用户只能判定功能坏了。所以按钮不再按选中数禁用，
        没选中/翻了页/超时这三种"点不动"都必须当场说出原因。
        """
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertIn("go.disabled = !!go._busy", html)
        self.assertNotIn("go.disabled = !n", html)
        self.assertIn("先在左栏点一下要识别的框", html)      # 没选中
        self.assertIn("先把左栏翻到那一页", html)            # 框在别的页
        self.assertIn("识别超时", html)                     # 请求超时
        self.assertIn("AbortController", html)
        # 失败不再只有 2.8 秒的 toast：要落到面板，逐条写原因，并给出路
        self.assertIn("页眉/页脚", html)
        self.assertIn("function writeToCursor", html)
        self.assertIn('id="ovResList"', html)
        with open(os.path.join(ROOT, "app", "server.py"), encoding="utf-8") as f:
            srv = f.read()
        # 常驻进程读 stdout 必须带超时，否则一次卡住就是永久"识别中…"
        self.assertIn("OCR_CALL_TIMEOUT", srv)
        self.assertIn("box.get(timeout=timeout)", srv)


    def test_region_split_multi_paragraphs(self):
        """框住含几段的区域时，必须按版式切段，不能拼成一长条。

        以前 _paras 只是 "".join(行)：一个框圈住三段，写进右栏就是一整段，
        用户说的"自己框选后结果不会自动排版（换行）"就是这个。
        """
        def mk(texts, ys, x0=50, x1=600):
            return [{"box": [x0, y, x1, y + 24], "text": t, "score": 0.99, "lines": []}
                    for t, y in zip(texts, ys)]

        items = mk(["第一段第一行，这段还没写完", "第一段第二行。",
                    "第二段第一行，换段了", "第二段第二行结束。"], [100, 130, 200, 230])
        paras = self.R._paras_of(items, [0, 0, 700, 400])
        self.assertEqual(len(paras), 2)
        self.assertTrue(paras[0].startswith("第一段第一行"))
        self.assertTrue(paras[1].startswith("第二段第一行"))
        # 段内的行仍要接起来（段落里不带行内断行）
        self.assertNotIn("\n", paras[0])

    def test_region_keeps_one_paragraph_whole(self):
        """行距正常的两行是同一段：不能因为切成"每行一段"又走向另一个极端。"""
        items = [{"box": [50, y, 600, y + 24], "text": t, "score": 0.99, "lines": []}
                 for t, y in zip(["一段第一行，没写完", "一段第二行结束。"], [100, 130])]
        paras = self.R._paras_of(items, [0, 0, 700, 400])
        self.assertEqual(len(paras), 1)
        self.assertEqual(paras[0], "一段第一行，没写完一段第二行结束。")

    def test_whole_page_box_drops_running_header(self):
        """几乎盖住整页的框 = 整页重来：页眉要按整页那套规矩剔掉。

        否则 wipe 模式会把页眉并进第一段（实测"需要考虑两个方面注册体系核查工作特点"），
        成稿和整页直出的结果不一致；只框页眉那一小块时反过来必须保留——那是用户特意圈的。
        """
        def ln(t, y0, y1):
            return {"box": [50, y0, 600, y1], "text": t, "score": 0.99, "lines": []}

        items = [ln("需要考虑两个方面", 12, 40),          # 页眉
                 ln("注册体系核查工作特点", 60, 88),
                 ln("器械上市注册中一个环节，监管部门对申请人注册申报承", 104, 131),
                 ln("诺的实地确证，技术支持审评审批决策。", 140, 167),
                 ln("桌面审评与现场核查结合，加大上市前风险管控力度，降", 182, 209),
                 ln("低上市产品质量安全风险，提升监管效能。", 219, 246)]
        full = self.R._paras_of(items, [20, 10, 980, 425], page_size=(1004, 431))
        self.assertFalse(any("需要考虑两个方面" in p for p in full), full)
        small = self.R._paras_of(items, [20, 5, 980, 45], page_size=(1004, 431))
        self.assertTrue(any("需要考虑两个方面" in p for p in small), small)

    def test_covers_page_threshold(self):
        self.assertTrue(self.R._covers_page([0, 0, 900, 400], 1004, 431))
        self.assertFalse(self.R._covers_page([0, 0, 900, 200], 1004, 431))
        self.assertFalse(self.R._covers_page([0, 0, 900, 400], 0, 431))

    def test_whole_page_box_uses_base_dropped_rows(self):
        """整页框重来时，底稿判过的页眉页脚要按同一结论剔掉。

        实测：底稿把 y=12..40 的"需要考虑两个方面"判成页眉丢了，框选重识别拿到的
        行框是 y=25..45，靠页面位置阈值差一点点就漏网，于是页眉被并进第一段。
        所以直接拿底稿的 dropped 框做参考，不再重新猜一遍。
        """
        items = [{"box": [55, 25, 226, 45], "text": "需要考虑两个方面", "score": 1.0, "lines": []},
                 {"box": [56, 67, 289, 94], "text": "注册体系核查工作特点", "score": 1.0, "lines": []},
                 {"box": [94, 109, 644, 136], "text": "器械上市注册中一个环节，监管部门对申请人", "score": 1.0, "lines": []},
                 {"box": [112, 144, 481, 172], "text": "注册申报承诺的实地确证。", "score": 1.0, "lines": []}]
        drops = [[50.0, 12.0, 222.0, 40.0]]
        ps = self.R._paras_of(items, [30, 25, 985, 428], page_size=(1004, 431), drop_boxes=drops)
        self.assertFalse(any("需要考虑两个方面" in p for p in ps), ps)
        self.assertTrue(any(p.startswith("注册体系核查工作特点") for p in ps), ps)

    def test_region_output_carries_paras(self):
        """接口要一直带着 paras：前端靠它决定分几段写回右栏。"""
        with open(os.path.join(ROOT, "scripts", "ocr_region.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn('"paras": paras', src)
        self.assertIn("lines_to_paragraphs", src)
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 多段框逐段落位，而不是把整串塞进一个输入框
        self.assertIn("function ovParas", html)
        self.assertIn("function fillParasFrom", html)
        self.assertIn("paras.length > 1", html)
        self.assertIn("已按段落分开写", html)

    def test_wipe_mode_is_optional_and_reversible(self):
        """清空右栏必须是可选的一种模式，不能替用户做主，而且必须能撤销。

        用户问的是"重识别是不是该清空右边"——答案是"可以，但得让人自己选"：
        默认只换选中框覆盖的段落，整页都识别错了才切到清空重填；
        清空是破坏性的，清空前一定存快照，工具条上要给撤销入口。
        """
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 两种模式并存，默认 replace
        self.assertIn('id="ovMode"', html)
        self.assertIn('<option value="replace" selected>', html)
        self.assertIn('<option value="wipe">', html)
        self.assertIn('S.ovMode === "wipe"', html)
        # 选择要记住（下次打开还是这个模式）
        self.assertIn('localStorage.setItem("wc.ovMode"', html)
        self.assertIn("function loadOvMode", html)
        # 清空前拍整栏快照进统一撤销栈，工具条上有一键撤销清空
        self.assertIn("function wipePageAndFill", html)
        self.assertIn("function undoWipe", html)
        self.assertIn('id="ovUndo"', html)
        wipe = html.split("function wipePageAndFill", 1)[1].split("function undoWipe", 1)[0]
        self.assertLess(wipe.index("const before = edSnap()"), wipe.index('t.value = ""'))
        self.assertIn("pushUndo(before", wipe)
        # 只清本页，不碰别的页
        self.assertIn("function pageFields", html)
        self.assertIn("+b.dataset.page === page", html)
        # 一次框选多行时按阅读顺序填，不按点选顺序
        self.assertIn("(a.g[1] - b.g[1]) || (a.g[0] - b.g[0])", html)
        # 定位不到不再丢进面板了事：补到本页末尾，且重复的不补
        self.assertIn("function appendToPageEnd", html)
        self.assertIn("const dup = nn.length > 4", html)


class TestEditIndent(unittest.TestCase):
    """编辑台回车：新起的一行要缩进两字，而且导出不能变成四字。

    根因是 textarea 的 text-indent 只作用于整段第一行，回车后是段内换行（w:br），
    新行顶格。所以分两头修：编辑时给新行垫两个全角空格，导出时按行拆成真段落、
    去掉行首空白，缩进交给样式。
    """

    def test_body_lines_split_and_strip(self):
        self.assertEqual(docx_style.body_lines("甲\n\u3000\u3000乙"), ["甲", "乙"])
        self.assertEqual(docx_style.body_lines("甲\r\n\r\n乙  "), ["甲", "乙"])
        self.assertEqual(docx_style.body_lines(""), [])
        # 段内的正常空格不动，只清行首行尾
        self.assertEqual(docx_style.body_lines(" 甲 乙 "), ["甲 乙"])

    def test_enter_makes_two_indented_paragraphs(self):
        from docx import Document
        from docx.oxml.ns import qn
        d = Document()
        docx_style.apply_page(d)
        docx_style.apply_styles(d)
        docx_style.add_body(d, "第一段文字\n\u3000\u3000第二段文字")
        texts = [p.text for p in d.paragraphs if p.text.strip()]
        self.assertEqual(texts, ["第一段文字", "第二段文字"])
        for p in d.paragraphs:
            if not p.text.strip():
                continue
            ind = p._p.pPr.find(qn("w:ind"))
            self.assertIsNotNone(ind)
            # 200 = 2 字符；垫进去的全角空格已被去掉，不会叠成四字
            self.assertEqual(ind.get(qn("w:firstLineChars")), "200")

    def test_markdown_splits_too(self):
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "a.md")
            md_out.write_markdown([P.Block(y0=0.0, kind="para", text="甲\n\u3000\u3000乙")], p)
            with open(p, encoding="utf-8") as f:
                txt = f.read()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(txt.strip(), "甲\n\n乙")

    def test_saved_edit_rebuilds_two_paragraphs(self):
        """保存修订那条真实链路：改字 → apply_edits → write_docx，回车也要成为两段。"""
        import apply_edits as A
        blocks = [{"kind": "para", "page": 1, "text": "原文一段"}]
        A.apply_edits(blocks, {"paras": {"0": "甲段文字\n\u3000\u3000乙段文字"}})
        self.assertEqual(blocks[0]["text"], "甲段文字\n\u3000\u3000乙段文字")
        tmp = tempfile.mkdtemp()
        try:
            out = os.path.join(tmp, "o.docx")
            P.write_docx(A.to_blocks(blocks), out)
            from docx import Document
            texts = [p.text for p in Document(out).paragraphs if p.text.strip()]
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(texts, ["甲段文字", "乙段文字"])

    def test_frontend_enter_indents(self):
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertIn("function edpEnterIndent", html)
        self.assertIn('const ins = "\\n\\u3000\\u3000";', html)
        self.assertIn('addEventListener("keydown", edpEnterIndent)', html)
        # 标题块不该缩进；表格格不走这条路
        self.assertIn('blk.classList.contains("p")', html)
        # Shift/Ctrl+Enter 是用户的换行自由，不能抢
        self.assertIn("e.shiftKey || e.ctrlKey", html)


class TestOverlayDefaultOn(unittest.TestCase):
    """进任务时识别框默认是开的（2026-12-15 按用户要求改），开关仍只有一个入口。

    复选框是浏览器会记状态的控件（刷新/回退会恢复勾选），
    一旦它和 S.ovOn 各说各话，用户看到的就是"框状态和实际能不能圈对不上"。
    """

    def test_single_switch_and_default_on(self):
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertIn('id="ovChk" autocomplete="off" checked', html)
        self.assertIn("function setOvOn", html)
        self.assertIn("setOvOn(true);", html)            # 进任务一律先开
        self.assertIn("setOvOn(e.target.checked)", html)
        # 关掉时把叠加层、结果面板、已选框一起清干净，别留半截状态
        self.assertIn('s.classList.remove("act")', html)
        self.assertIn("S.ovMiss = [];", html)


class TestCopyAllText(unittest.TestCase):
    """复制全文：给要粘到现有文档的人，不要 Word 的文件头和样式。"""

    def test_button_and_plain_text_extraction(self):
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertIn('id="edCopy"', html)
        self.assertIn("function plainAllText", html)
        self.assertIn("function copyPlainText", html)
        # 取的是右栏 DOM（当前文字，含未保存改动），不是重新向服务端要底稿
        self.assertIn('paper.querySelectorAll(".blk")', html)
        self.assertIn("textarea.edp", html)
        self.assertIn('cells.join("\\t")', html)   # 表格按格用制表符分开
        self.assertIn('out.join("\\n")', html)     # 块之间用换行，粘进去就是段落
        self.assertIn("未保存的改动", html)        # 明说复制的是当下看到的
        # 剪贴板失败要有后退路，还要把光标还给人家
        self.assertIn('document.execCommand("copy")', html)
        self.assertIn("setSelectionRange(sel[0], sel[1])", html)


class TestClearJobs(unittest.TestCase):
    """首页「清空」：只删真任务目录，跑着的先取消不删，目录外的绝不碰。"""

    def setUp(self):
        import shutil
        import server
        self.shutil = shutil
        self.server = server
        self.tmp = tempfile.mkdtemp()
        self._work, self._jobs = server.WORK_DIR, dict(server.JOBS)
        server.WORK_DIR = self.tmp
        server.JOBS.clear()

    def tearDown(self):
        self.server.WORK_DIR = self._work
        self.server.JOBS.clear()
        self.server.JOBS.update(self._jobs)
        self.shutil.rmtree(self.tmp, ignore_errors=True)

    def _mk(self, jid, status="done"):
        pdf = os.path.join(self.tmp, jid + ".pdf")
        with open(pdf, "wb") as f:
            f.write(b"%PDF-1.4")
        j = self.server.Job(jid, jid + ".pdf", pdf, {})
        j.status = status
        j.save()                      # 真任务落盘后一定有 job.json，删除守卫以此为准
        with self.server.JOBS_LOCK:
            self.server.JOBS[jid] = j
        return j

    def test_deletes_only_real_jobs(self):
        a = self._mk("aaaa1111")
        b = self._mk("bbbb2222")
        # 不是任务的东西：没有 job.json 的目录、下划线目录、散文件
        os.makedirs(os.path.join(self.tmp, "cccc3333"))
        os.makedirs(os.path.join(self.tmp, "_uploads"))
        open(os.path.join(self.tmp, "notes.txt"), "w").write("x")

        r = self.server.clear_jobs()

        self.assertEqual(r["deleted"], 2)
        self.assertFalse(os.path.isdir(a.dir))
        self.assertFalse(os.path.isdir(b.dir))
        for name in ("cccc3333", "_uploads"):
            self.assertTrue(os.path.isdir(os.path.join(self.tmp, name)), name)
        self.assertTrue(os.path.isfile(os.path.join(self.tmp, "notes.txt")))
        self.assertEqual(len(self.server.JOBS), 0)

    def test_running_is_canceled_not_deleted(self):
        j = self._mk("dddd4444", status="running")
        r = self.server.clear_jobs()
        self.assertEqual(r["deleted"], 0)
        self.assertEqual(r["kept"], ["dddd4444"])
        self.assertTrue(os.path.isdir(j.dir))
        self.assertTrue(j.cancel_flag)
        self.assertEqual(j.status, "running")   # 由子进程收尾，这里不谎报
        self.assertIn("dddd4444", self.server.JOBS)

    def test_dir_outside_workdir_is_refused(self):
        j = self._mk("eeee5555")
        outside = tempfile.mkdtemp()
        try:
            open(os.path.join(outside, "job.json"), "w").write("{}")
            j.dir = outside                       # 伪造：指向 work 之外
            r = self.server.clear_jobs()
            self.assertEqual(r["deleted"], 0)
            self.assertEqual(r["failed"], [os.path.basename(outside)])
            self.assertTrue(os.path.isdir(outside))
        finally:
            self.shutil.rmtree(outside, ignore_errors=True)

    def test_dir_without_job_json_is_refused(self):
        j = self._mk("11112222")
        os.remove(os.path.join(j.dir, "job.json"))
        r = self.server.clear_jobs()
        self.assertEqual(r["deleted"], 0)
        self.assertEqual(r["failed"], ["11112222"])
        self.assertTrue(os.path.isdir(j.dir))

    def test_second_clear_is_noop(self):
        self._mk("ffff6666")
        self.assertEqual(self.server.clear_jobs()["deleted"], 1)
        r = self.server.clear_jobs()
        self.assertEqual((r["deleted"], r["kept"], r["failed"]), (0, [], []))


class TestIssueNavigation(unittest.TestCase):
    """自检的疑点要能点着走。

    自检报告一直在点「第 3 页有 2 处低置信」，可界面上只有一句悬停文字：
    发现了问题，却不告诉人去哪儿看。这一版把行级疑点摊成清单，连页码、
    置信度、原行原文一起给前端，点一条直接送到那一段并选中——
    发现的成果要能变成手上的动作，否则等于白查。
    """

    def _handler(self):
        import server

        class FakeH:
            out = None

            def _json(self, obj, code=200):
                self.out = obj
                return obj

            def _err(self, msg, code=400):
                self.out = {"ok": False, "error": msg, "code": code}
                return self.out

        return server, FakeH()

    def _job(self, lines, notes=None):
        import json
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        with open(os.path.join(d, "base.json"), "w", encoding="utf-8") as f:
            json.dump({"lines": lines}, f, ensure_ascii=False)
        if notes is not None:
            with open(os.path.join(d, "audit_summary.json"), "w", encoding="utf-8") as f:
                json.dump({"issues": notes}, f, ensure_ascii=False)
        return type("J", (), {"base": os.path.join(d, "base.json"), "dir": d})()

    def test_low_confidence_and_dropped_are_listed(self):
        server, h = self._handler()
        job = self._job([
            {"page": 2, "text": "正文行", "score": 0.55, "box": [10, 200, 300, 230]},
            {"page": 1, "text": "页眉行", "score": 0.99, "box": [10, 10, 300, 40], "dropped": True},
            {"page": 2, "text": "好行", "score": 0.99, "box": [10, 100, 300, 130]},
            {"page": 2, "text": "   ", "score": 0.01, "box": [0, 0, 1, 1]},
        ])
        out = server.Handler._issues(h, job)
        self.assertTrue(out["ok"])
        self.assertEqual(out["counts"]["total"], 2)
        self.assertEqual(out["counts"]["low"], 1)
        self.assertEqual(out["counts"]["dropped"], 1)
        self.assertEqual(out["counts"]["open"], 2)      # 还没人核过
        self.assertEqual(out["counts"]["acked"], 0)
        self.assertFalse(any(i["acked"] for i in out["items"]))
        # 按页、按行位置排：核对时顺着往下走，不用来回跳
        got = [(i["kind"], i["page"], i["text"]) for i in out["items"]]
        self.assertEqual(got, [("dropped", 1, "页眉行"), ("low", 2, "正文行")])
        self.assertEqual(out["items"][1]["score"], 0.55)
        self.assertTrue(out["items"][1]["why"])
        # 空行不该占位
        self.assertNotIn("", [i["text"] for i in out["items"]])

    def test_threshold_matches_audit(self):
        """清单的阈值必须和自检报告同口径，不然两处说的数不一样。"""
        server, h = self._handler()
        job = self._job([{"page": 1, "text": "临界行", "score": 0.90, "box": [0, 0, 1, 1]}])
        self.assertEqual(server.Handler._issues(h, job)["counts"]["total"], 0)
        job2 = self._job([{"page": 1, "text": "临界行", "score": 0.899, "box": [0, 0, 1, 1]}])
        self.assertEqual(server.Handler._issues(h, job2)["counts"]["total"], 1)

    def test_missing_base_is_refused(self):
        server, h = self._handler()
        job = type("J", (), {"base": os.path.join(ROOT, "no_such_base.json"),
                             "dir": tempfile.gettempdir()})()
        out = server.Handler._issues(h, job)
        self.assertFalse(out["ok"])
        self.assertEqual(out["code"], 409)

    def test_audit_notes_come_along(self):
        server, h = self._handler()
        job = self._job([], notes=[{"title": "编号疑似重复", "detail": "2 处"}])
        out = server.Handler._issues(h, job)
        self.assertEqual(out["counts"]["total"], 0)
        self.assertEqual(out["notes"][0]["title"], "编号疑似重复")

    def test_frontend_wiring(self):
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        # 胶囊必须是按钮（可点），不是只能悬停的 span
        self.assertIn('<button class="ed-chip" id="edIssue"', html)
        self.assertIn("/issues", html)
        self.assertIn("function renderIssuePop", html)
        self.assertIn("function gotoIssue", html)
        self.assertIn("function loadIssues", html)
        # 到了就选中那几字，而不是只把页面滚过去
        self.assertIn("hit.setSelectionRange", html)
        # 换任务要清掉上一个任务的清单
        self.assertIn("S.issues = null;", html)


class TestIssueAck(unittest.TestCase):
    """疑点要能标「已核」，而且标了要算数。

    清单是照底稿现算的，不记进度的话刷新一次全回到未核——十几页的稿子核到
    第 8 条去喝口水，回来又得从第 1 条找，于是人干脆不核。这里记「哪几条看过」，
    底稿和成稿一概不碰；重跑 OCR（换了任务目录）也不该继承旧进度。
    """

    def _handler(self):
        import server

        class FakeH:
            out = None

            def _json(self, obj, code=200):
                self.out = obj
                return obj

            def _err(self, msg, code=400):
                self.out = {"ok": False, "error": msg, "code": code}
                return self.out

        return server, FakeH()

    def _job(self, lines):
        import json
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        with open(os.path.join(d, "base.json"), "w", encoding="utf-8") as f:
            json.dump({"lines": lines}, f, ensure_ascii=False)
        return type("J", (), {"base": os.path.join(d, "base.json"), "dir": d})()

    LINES = [
        {"page": 1, "text": "第一处低置信", "score": 0.42, "box": [10, 300, 300, 330]},
        {"page": 1, "text": "页眉行", "score": 0.99, "box": [10, 10, 300, 40], "dropped": True},
        {"page": 2, "text": "第二处低置信", "score": 0.61, "box": [10, 200, 300, 230]},
        {"page": 2, "text": "干净行", "score": 0.99, "box": [10, 400, 300, 430]},
    ]

    def test_key_is_stable_and_unique(self):
        """同一处疑点每次算出来的键必须一样，否则存的标记下次对不上。"""
        server, h = self._handler()
        job = self._job(self.LINES)
        a = server.Handler._issues(h, job)["items"]
        b = server.Handler._issues(h, job)["items"]
        self.assertEqual([i["key"] for i in a], [i["key"] for i in b])
        self.assertEqual(len({i["key"] for i in a}), len(a))
        # 页/框/文字任一不同就是另一处
        k = server._issue_key
        self.assertNotEqual(k("low", 1, [10, 300, 300, 330], "甲"),
                            k("low", 2, [10, 300, 300, 330], "甲"))
        self.assertNotEqual(k("low", 1, [10, 300, 300, 330], "甲"),
                            k("low", 1, [10, 300, 300, 330], "乙"))

    def test_ack_one_survives_a_reload(self):
        server, h = self._handler()
        job = self._job(self.LINES)
        it = server.Handler._issues(h, job)["items"][0]
        out = server.Handler._ack_issues(h, job, {"keys": [it["key"]], "ack": True})
        self.assertTrue(out["ok"])
        self.assertEqual(out["counts"], {"total": 3, "open": 2, "acked": 1})
        # 重新拉清单：标记还在，而且只落在这一条上
        again = server.Handler._issues(h, job)
        got = {i["text"]: i["acked"] for i in again["items"]}
        self.assertEqual(got, {"页眉行": True, "第一处低置信": False, "第二处低置信": False})
        self.assertEqual(again["counts"]["open"], 2)
        # 记录单独存一个文件，底稿一个字节都不该动
        self.assertTrue(os.path.isfile(os.path.join(job.dir, "issues_ack.json")))

    def test_ack_then_unack(self):
        """标错了要能撤：撤销必须真的把记录删掉，不是再写个 False 进去。"""
        server, h = self._handler()
        job = self._job(self.LINES)
        items = server.Handler._issues(h, job)["items"]
        keys = [i["key"] for i in items]
        server.Handler._ack_issues(h, job, {"keys": keys, "ack": True})
        self.assertEqual(server.Handler._issues(h, job)["counts"]["open"], 0)
        out = server.Handler._ack_issues(h, job, {"keys": [keys[0]], "ack": False})
        self.assertEqual(out["counts"]["open"], 1)
        ack = server._load_ack(job)
        self.assertNotIn(keys[0], ack)
        self.assertEqual(len(ack), 2)

    def test_ack_all_and_clear(self):
        """「全都看过了」按现算的清单落；清空要能回到一条未核都没标的状态。"""
        server, h = self._handler()
        job = self._job(self.LINES)
        out = server.Handler._ack_issues(h, job, {"all": True, "ack": True})
        self.assertEqual(out["counts"]["total"], 3)
        self.assertEqual(out["counts"]["open"], 0)
        out = server.Handler._ack_issues(h, job, {"all": True, "ack": False})
        self.assertEqual(out["counts"]["open"], 3)
        self.assertEqual(server._load_ack(job), {})

    def test_unknown_key_is_refused(self):
        """前端换了任务、底稿重跑过，旧键写进去就是假进度——当场拒掉，别存脏数据。"""
        server, h = self._handler()
        job = self._job(self.LINES)
        out = server.Handler._ack_issues(h, job, {"keys": ["low:9:0,0:deadbeef"], "ack": True})
        self.assertFalse(out["ok"])
        self.assertEqual(out["code"], 409)
        self.assertEqual(server._load_ack(job), {})

    def test_empty_request_is_refused(self):
        server, h = self._handler()
        job = self._job(self.LINES)
        out = server.Handler._ack_issues(h, job, {"ack": True})
        self.assertFalse(out["ok"])
        self.assertEqual(out["code"], 400)

    def test_no_base_is_refused(self):
        server, h = self._handler()
        job = type("J", (), {"base": os.path.join(ROOT, "no_such_base.json"),
                             "dir": tempfile.gettempdir()})()
        out = server.Handler._ack_issues(h, job, {"keys": ["x"], "ack": True})
        self.assertFalse(out["ok"])
        self.assertEqual(out["code"], 409)

    def test_broken_ack_file_does_not_break_list(self):
        """记录文件坏了就当没核过，不能因此让整张清单打不开。"""
        server, h = self._handler()
        job = self._job(self.LINES)
        with open(os.path.join(job.dir, "issues_ack.json"), "w", encoding="utf-8") as f:
            f.write("{ 这不是 json")
        out = server.Handler._issues(h, job)
        self.assertTrue(out["ok"])
        self.assertEqual(out["counts"]["open"], 3)

    def test_frontend_wiring(self):
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertIn("/issues/ack", html)
        self.assertIn("function ackIssue", html)
        self.assertIn("function ackCurrent", html)
        self.assertIn("function showAckBar", html)
        self.assertIn('id="ackBar"', html)
        self.assertIn("function recountIssues", html)
        # 换任务必须把「核过」条一起清掉，否则会标到上一个任务头上
        self.assertIn("hideAckBar();             // 「核过」条跟着任务走", html)
        # 胶囊要说还剩几处，不能核完了还亮着「N 处待核」
        self.assertIn('chip.textContent = open ? open + " 处待核" : "疑点已核完"', html)
        # 标一条不该顺手关掉整个清单（人还要接着往下核）
        self.assertIn("pop.scrollTop = keep", html)


class TestTableStructure(unittest.TestCase):
    """表格要能增删行列。

    OCR 把 4 列认成 3 列时，此前只能去 Word 里补——而保存修订是按 blocks.json
    重印的，Word 里补的列会连同填的字一起被冲掉，"看着能改，实际白改"。
    这一版把整张表的网格也纳进修订：增删行列和改字走同一条重印路径。
    """

    def setUp(self):
        import json
        import shutil
        import server
        self.json, self.shutil, self.server = json, shutil, server
        self.tmp = tempfile.mkdtemp()
        self._work = server.WORK_DIR
        server.WORK_DIR = self.tmp

        class FakeH:
            out = None

            def _json(self, obj, code=200):
                self.out = obj
                return obj

            def _err(self, msg, code=400):
                self.out = {"ok": False, "error": msg, "code": code}
                return self.out

        # _rebuild 在"全清空"时会回调 _reset_edits，替身得借来真身的那两个方法
        FakeH._reset_edits = server.Handler._reset_edits
        FakeH._blocks_from_docx = server.Handler._blocks_from_docx
        self.h = FakeH()

    def tearDown(self):
        self.server.WORK_DIR = self._work
        self.shutil.rmtree(self.tmp, ignore_errors=True)

    def _job(self, rows, opts=None):
        j = self.server.Job("7ab0c1d2", "t.pdf", os.path.join(self.tmp, "t.pdf"), opts or {})
        with open(j.blocks, "w", encoding="utf-8") as f:
            self.json.dump([{"kind": "para", "text": "表前说明。", "level": 0, "page": 1, "rows": []},
                            {"kind": "table", "text": "", "level": 0, "page": 1, "rows": rows}],
                           f, ensure_ascii=False)
        return j

    def _write_edits(self, j, tables=None, cells=None):
        with open(j.edits, "w", encoding="utf-8") as f:
            self.json.dump({"paras": {}, "cells": cells or {}, "tables": tables or {}},
                           f, ensure_ascii=False)

    def test_clean_grid_pads_ragged_rows(self):
        """插一行空行只有 0 个格子，参差下去 docx 会印出缺格子的表。"""
        got = self.server._clean_grid([["a"], ["b", "c"], ["d", "e", "f"]])
        self.assertEqual(got, [["a", "", ""], ["b", "c", ""], ["d", "e", "f"]])

    def test_clean_grid_rejects_junk(self):
        for bad in ([], [[]], "x", [["a"], "b"], [["a"], None]):
            self.assertIsNone(self.server._clean_grid(bad), repr(bad))
        self.assertIsNotNone(self.server._clean_grid([[1, 2]]))

    def test_editable_prefers_saved_grid(self):
        """增删过行列的表，_editable 要回网格态，且 orig_rows 仍是原稿（前端拿它做 diff 基准）。"""
        j = self._job([["序号", "项目"], ["1", "外观"]])
        self._write_edits(j, tables={"1": [["序号", "项目", "结果"],
                                           ["1", "外观", "合格"],
                                           ["2", "尺寸", "合格"]]})
        out = self.server.Handler._editable(self.h, j)
        tbl = [b for b in out["blocks"] if b["kind"] == "table"][0]
        self.assertEqual([len(r) for r in tbl["rows"]], [3, 3, 3])
        self.assertEqual(len(tbl["rows"]), 3)
        self.assertEqual(len(tbl["orig_rows"]), 2)
        self.assertTrue(tbl["edited"])

    def test_rebuild_prints_grid_and_logs_structure(self):
        j = self._job([["序号", "项目"], ["1", "外观"]], {"format": "docx"})
        grid = [["序号", "项目", "结果"], ["1", "外观", "合格"],
                ["", "", ""], ["2", "尺寸", "合格"]]
        err = self.server.Handler._rebuild(self.h, j, {"tables": {"1": grid}})
        self.assertEqual(err, "", err)
        from docx import Document
        t = Document(j.docx).tables[0]
        self.assertEqual((len(t.rows), len(t.columns)), (4, 3))
        self.assertEqual([c.text for c in t.rows[3].cells], ["2", "尺寸", "合格"])
        log = open(j.changelog, encoding="utf-8").read()
        self.assertIn("加 2 行", log)
        self.assertIn("加 1 列", log)
        # 结构变了就只记一条：插行会让后面每行下移，逐格比等于把整表算成改了字
        self.assertEqual(log.count("| 1 |"), 1)
        self.assertNotIn("| 2 |", log)
        saved = self.json.load(open(j.edits, encoding="utf-8"))
        self.assertEqual(saved["tables"]["1"], grid)

    def test_cells_ignored_for_gridded_block(self):
        """整表重排后旧下标已经错位，再按 cells 改一遍会把字写到别的格子里。"""
        j = self._job([["A", "B"], ["C", "D"]], {"format": "docx"})
        err = self.server.Handler._rebuild(
            self.h, j, {"tables": {"1": [["A", "B"], ["C", "D"], ["E", "F"]]},
                        "cells": {"1:0:0": "应该被忽略"}})
        self.assertEqual(err, "", err)
        saved = self.json.load(open(j.edits, encoding="utf-8"))
        self.assertEqual(saved["cells"], {})
        from docx import Document
        t = Document(j.docx).tables[0]
        self.assertEqual([c.text for c in t.rows[0].cells], ["A", "B"])

    def test_all_empty_still_resets(self):
        """多了 tables 这个键以后，"三样都空就回退原稿"不能被漏判。"""
        j = self._job([["A", "B"]], {"format": "docx"})
        self._write_edits(j, tables={"1": [["A", "B"], ["C", "D"]]})
        self.assertTrue(os.path.isfile(j.edits))
        err = self.server.Handler._rebuild(self.h, j, {"paras": {}, "cells": {}, "tables": {}})
        self.assertEqual(err, "", err)
        self.assertFalse(os.path.isfile(j.edits))

    def test_grid_for_non_table_block_is_dropped(self):
        j = self._job([["A", "B"]], {"format": "docx"})
        err = self.server.Handler._rebuild(self.h, j, {"paras": {"0": "表前说明改。"},
                                                       "tables": {"0": [["x"]]}})
        self.assertEqual(err, "", err)
        saved = self.json.load(open(j.edits, encoding="utf-8"))
        self.assertNotIn("0", saved.get("tables") or {})

    def test_edits_count_includes_tables(self):
        import json
        p = os.path.join(self.tmp, "e.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"paras": {"0": "a"}, "cells": {}, "tables": {"1": [["x"]]}}, f)
        self.assertEqual(self.server._edits_count(p), 2)

    def test_frontend_wires_table_ops(self):
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        for s in ("function tblHtml", "function tblOp", "function tblGrid",
                  'data-op="row+"', 'data-op="col+"', 'data-op="row-"', 'data-op="col-"'):
            self.assertIn(s, html)
        # 增删行列和改字必须同一次提交，否则重印时网格被 cells 覆盖掉
        self.assertIn("tables[b.i] = grid", html)
        # "这一回改了没有"要和上次保存后的样子比，不然存完还一直显示未保存
        self.assertIn("tblDiffCount(grid, b.rows || [])", html)
        # 满一行/一列时不能删成没有表
        self.assertIn("再删整张表就没了", html)


class TestUndoStack(unittest.TestCase):
    """整栏撤销栈：结构化动作（插行删列、重识别写回、清空重填）必须能退回去。

    用户报过"改错一段撤不回来"：textarea 原生的 Ctrl+Z 只管当前那个输入框，
    对"点了＋列"、对"重识别把这一段盖掉了"完全无感。这里固定住三件事——
    快照要覆盖整栏（含表格网格）、动手前拍而不是动完拍、打字时不能抢原生撤销。
    """

    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            cls.html = f.read()

    def _fn(self, name, end):
        """抠出某个函数的源码，用来断言"顺序"这种全文搜不出来的事。"""
        body = self.html.split("function " + name, 1)[1]
        return body.split("function " + end, 1)[0]

    def test_snapshot_covers_paragraphs_and_tables(self):
        src = self._fn("edSnap()", "pushUndo")
        self.assertIn('textarea.edp', src)
        self.assertIn("tblGrid(b.i)", src)
        self.assertIn("grids[b.i] = g", src)
        # 表格必须按整张网格记：只记字的话，撤销"插了一行"只会把字还原、行还在
        self.assertIn("function tblRedraw", self.html)

    def test_snapshot_taken_before_mutating(self):
        # 表格：先拍再 splice
        op = self._fn("tblOp(op)", "bindEditable")
        self.assertLess(op.index("const before = edSnap()"), op.index("grid.splice("))
        self.assertIn("pushUndo(before, lab, \"table\")", op)
        # 清空重填：先拍再清
        wipe = self._fn("wipePageAndFill(page, texts)", "undoWipe")
        self.assertLess(wipe.index("const before = edSnap()"), wipe.index('t.value = ""'))
        self.assertIn('pushUndo(before, "清空第 "', wipe)
        # 重识别写回：先拍再往右栏写
        reocr = self._fn("ovReocr()", "loadEditable")
        self.assertLess(reocr.index("const before = edSnap()"), reocr.index("ta.value = out"))
        self.assertIn('pushUndo(before, "重识别写回', reocr)
        # 面板里「写入右栏光标处」也算改动
        self.assertIn('pushUndo(before, "写入面板里的识别结果"', self.html)

    def test_no_change_does_not_push(self):
        """没改动也压栈的话，撤销按一下像没反应——必须比一遍快照再决定。"""
        src = self._fn("pushUndo(before, label, kind)", "edRestore")
        self.assertIn("JSON.stringify(before) === JSON.stringify(edSnap())", src)
        self.assertIn("return false", src)

    def test_ctrl_z_yields_to_native_typing_undo(self):
        """正在输入框里打字时，Ctrl+Z 要留给浏览器逐字撤。"""
        self.assertIn("function caretFieldDirty", self.html)
        self.assertIn("caretFieldDirty() || (inField && !S.undo.length)", self.html)
        self.assertIn('e.key.toLowerCase() === "z"', self.html)
        # 有重做就得能按：Ctrl+Shift+Z
        self.assertIn("if (redo) doRedo(); else doUndo();", self.html)
        self.assertIn('id="edUndo"', self.html)
        self.assertIn('id="edRedo"', self.html)

    def test_undo_says_what_it_undid(self):
        """撤销完必须说清撤掉的是哪一步，否则整栏回滚看着像"字自己变了"。"""
        self.assertIn('toast("已撤销：" + it.label)', self.html)
        self.assertIn('toast("已重做：" + it.label)', self.html)
        self.assertIn('u.title = top ? "撤销上一步：" + top.label', self.html)

    def test_stack_is_per_task(self):
        """换任务/重载底稿必须清栈，否则撤销会把上一份任务的文字滚进来。"""
        open_job = self.html.split("async function openJob", 1)[1].split("async function loadEditable", 1)[0]
        self.assertIn("S.undo = []; S.redo = [];", open_job)
        load = self.html.split("async function loadEditable", 1)[1].split("function edpEnterIndent", 1)[0]
        self.assertIn("S.undo = []; S.redo = [];", load)

    def test_wipe_undo_only_for_wipe(self):
        """「撤销清空」只在栈顶就是清空时才亮，否则按下去撤的是别的动作。"""
        self.assertIn('ov.hidden = !(top && top.kind === "wipe")', self.html)
        src = self._fn("undoWipe()", "loadEditable")
        self.assertIn('top.kind !== "wipe"', src)
        self.assertIn("doUndo()", src)


class TestNumCheck(unittest.TestCase):
    """数字与编号：认字对了，数字也可能错。

    OCR 认错偏旁一眼就看出来；数字错一位（3 万变 30 万、第 3 条跳成第 5 条）
    字形上完全正常，只有逐位对着原件比才看得见。这里钉两头：该报的要报出来，
    不该报的（差一层的两种写法、表格里的独立序号）别乱报。
    """

    def _items(self, texts, page=1):
        return numcheck.check_texts([{"blk": i, "page": page, "text": t}
                                     for i, t in enumerate(texts)])

    def test_chinese_and_upper_money(self):
        self.assertEqual(numcheck.cn_int("十一"), 11)
        self.assertEqual(numcheck.cn_int("二十"), 20)
        self.assertIsNone(numcheck.cn_int("甲乙"))       # 认不出就别报
        self.assertEqual(numcheck.money_of_upper("叁万圆整"), 30000.0)
        self.assertEqual(numcheck.money_of_upper("壹仟贰佰元整"), 1200.0)
        self.assertAlmostEqual(
            numcheck.money_of_upper("贰拾叁万肆仟伍佰陆拾柒元捌角玖分"), 234567.89)
        self.assertIsNone(numcheck.money_of_upper("没有金额"))

    def test_money_upper_lower_must_agree(self):
        self.assertEqual(self._items(["合同金额：人民币叁万圆整（小写 30,000.00 元）"]), [])
        bad = self._items(["合同金额：人民币叁万圆整（小写 3000 元）"])
        self.assertEqual([i["kind"] for i in bad], ["money"])
        # 两个数各是多少都要写清楚，人才知道该改哪一边
        self.assertIn("30,000 元", bad[0]["why"])
        self.assertIn("3,000 元", bad[0]["why"])
        self.assertEqual(bad[0]["hit"], "叁万圆整")

    def test_number_shape_suspects(self):
        got = self._items(["预算 １２３４ 元，另有 12,34 元，还有 1234.567 元"])
        self.assertEqual([i["kind"] for i in got], ["numfmt", "numfmt", "numfmt"])
        hits = [i["hit"] for i in got]
        self.assertIn("１２３４", hits)          # 全角：导出后检索/对账都对不上
        self.assertIn("12,34", hits)             # 千分位错位：容易少数一位
        self.assertIn("1234.567", hits)          # 金额小数超过两位

    def test_sequence_jump_dup_back(self):
        jump = self._items(["一、总体要求", "三、主要任务"])
        self.assertEqual(jump[0]["kind"], "seq")
        self.assertIn("缺「二、」", jump[0]["why"])

        self.assertIn("重号", self._items(["1.材料", "1.设备"])[0]["why"])
        self.assertIn("倒退", self._items(["二、甲", "一、乙"])[0]["why"])
        # 缺得多就别把十几条序号全列出来，说清从哪到哪、共几条
        far = self._items(["一、甲", "十一、乙"])[0]["why"]
        self.assertIn("从「二、」到「十、」缺 9 条", far)

    def test_style_change_only_within_level(self):
        """同一个层级里全角括号变半角是硬错；不同层级本来就是两套写法，不算。"""
        got = self._items(["（一）甲", "(二)乙"])
        self.assertEqual([i["kind"] for i in got], ["numstyle"])
        self.assertEqual(self._items(["一、甲", "1.乙"]), [])
        # 同号不同写法只在「重号」里说一遍，不重复报体例
        self.assertEqual([i["kind"] for i in self._items(["1.甲", "1、乙"])], ["seq"])

    def test_cells_carry_coordinates_and_skip_sequence(self):
        blocks = [{"blk": 0, "page": 1, "where": "para", "text": "一、甲"},
                  {"blk": 1, "page": 1, "where": "para", "text": "二、乙"},
                  {"blk": 9, "page": 1, "where": "cell", "cell": "9:1:2",
                   "text": "１２３４"}]
        got = numcheck.check_texts(blocks)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["cell"], "9:1:2")
        self.assertEqual(got[0]["where"], "cell")

    def test_no_page_zero_in_wording(self):
        """自检报告里段落没有页号，文案不能写成「第 0 页」。"""
        got = numcheck.check_texts([{"blk": 0, "page": 0, "text": "一、甲"},
                                    {"blk": 1, "page": 0, "text": "三、乙"}])
        self.assertNotIn("第 0 页", got[0]["why"])
        self.assertIn("缺「二、」", got[0]["why"])

    def test_kind_labels_are_shared(self):
        """报告和界面用同一套叫法，别一处叫「金额大小写对不上」一处叫 money。"""
        self.assertEqual(set(numcheck.KIND_LABEL), {"money", "numfmt", "seq", "numstyle"})


class TestNumIssues(unittest.TestCase):
    """数字与编号要进同一张清单、同一套「已核」——报告里有、界面里没有，人只会两个都不信。"""

    def _handler(self):
        import server

        class FakeH:
            out = None

            def _json(self, obj, code=200):
                self.out = obj
                return obj

            def _err(self, msg, code=400):
                self.out = {"ok": False, "error": msg, "code": code}
                return self.out

        return server, FakeH()

    def _job(self, blocks=None, lines=None, edits=None, base_paras=None):
        import json
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        base = {"lines": lines or []}
        if base_paras is not None:
            base["paragraphs"] = base_paras
        with open(os.path.join(d, "base.json"), "w", encoding="utf-8") as f:
            json.dump(base, f, ensure_ascii=False)
        if blocks is not None:
            with open(os.path.join(d, "blocks.json"), "w", encoding="utf-8") as f:
                json.dump(blocks, f, ensure_ascii=False)
        if edits is not None:
            with open(os.path.join(d, "edits.json"), "w", encoding="utf-8") as f:
                json.dump(edits, f, ensure_ascii=False)
        return type("J", (), {"base": os.path.join(d, "base.json"),
                              "blocks": os.path.join(d, "blocks.json"),
                              "edits": os.path.join(d, "edits.json"),
                              "dir": d})()

    def test_num_items_merge_into_issues(self):
        server, h = self._handler()
        job = self._job(
            blocks=[{"kind": "para", "text": "一、总体要求", "page": 1, "level": 0},
                    {"kind": "para", "text": "三、主要任务", "page": 2, "level": 0}],
            lines=[{"page": 2, "text": "低置信行", "score": 0.5, "box": [10, 100, 300, 130]}])
        out = server.Handler._issues(h, job)
        self.assertEqual(out["counts"]["num"], 1)
        self.assertEqual(out["counts"]["total"], 2)
        # 同一页先看认字（行位置），再看数字编号（块顺序）
        self.assertEqual([i["kind"] for i in out["items"]], ["low", "seq"])
        self.assertEqual(out["items"][1]["tag"], "序号不连续")
        self.assertEqual(out["items"][1]["blk"], 1)
        self.assertTrue(out["items"][1]["key"])

    def test_fixed_number_stops_being_reported(self):
        """改对了就别再报：读的是「原稿 + 已改」，不是底稿。"""
        server, h = self._handler()
        job = self._job(blocks=[{"kind": "para", "text": "一、总体", "page": 1},
                                {"kind": "para", "text": "三、主要", "page": 1}],
                        edits={"paras": {"1": "二、主要"}})
        self.assertEqual(server.Handler._issues(h, job)["counts"]["num"], 0)

    def test_table_grid_edits_are_respected(self):
        server, h = self._handler()
        job = self._job(blocks=[{"kind": "table", "rows": [["１２３４", "元"]], "page": 1}],
                        edits={"tables": {"0": [["1234", "元"]]}})
        self.assertEqual(server.Handler._issues(h, job)["counts"]["num"], 0)

    def test_cell_issue_is_ackable_and_jumpable(self):
        server, h = self._handler()
        job = self._job(blocks=[{"kind": "table", "rows": [["１２３４", "元"]], "page": 1}])
        out = server.Handler._issues(h, job)
        self.assertEqual(out["counts"]["num"], 1)
        it = out["items"][0]
        self.assertEqual(it["cell"], "0:0:0")        # 前端按这个 data-k 落到那一格
        self.assertEqual(it["blk"], 0)
        r = server.Handler._ack_issues(h, job, {"keys": [it["key"]], "ack": True})
        self.assertTrue(r["ok"])
        self.assertTrue(server.Handler._issues(h, job)["items"][0]["acked"])

    def test_key_is_stable_across_recomputes(self):
        server, h = self._handler()
        job = self._job(blocks=[{"kind": "para", "text": "一、甲", "page": 1},
                                {"kind": "para", "text": "三、乙", "page": 1}])
        a = server.Handler._issues(h, job)["items"][0]["key"]
        b = server.Handler._issues(h, job)["items"][0]["key"]
        self.assertEqual(a, b)

    def test_old_job_falls_back_to_base_paragraphs(self):
        """老任务没有 blocks.json：仍要报出来，只是没有块坐标（前端退回按原文找）。"""
        server, h = self._handler()
        job = self._job(base_paras=[{"page": 1, "text": "一、甲"},
                                    {"page": 1, "text": "三、乙"}])
        out = server.Handler._issues(h, job)
        self.assertEqual(out["counts"]["num"], 1)
        self.assertEqual(out["items"][0]["blk"], -1)

    def test_frontend_renders_and_jumps_num_items(self):
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertIn("数字编号", html)                    # 表头/胶囊要说这一类
        self.assertIn("(it.tag || \"数字编号\")", html)
        self.assertIn("ii.num", html)                      # 与低置信分开着色
        self.assertIn("function selectInField", html)
        # 表格里那一格要落到 data-k，正文段落落到 data-i
        self.assertIn("textarea.edc[data-k=", html)
        self.assertIn("textarea.edp[data-i=", html)


class TestAuditNumSection(unittest.TestCase):
    """自检报告里的数字与编号，必须和界面同一口径（同一份 numcheck）。"""

    def test_report_and_summary_carry_num_issues(self):
        import json
        import audit
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        p = os.path.join(d, "a.docx")
        doc = docx.Document()
        doc.add_paragraph("一、总体要求")
        doc.add_paragraph("三、主要任务")
        doc.add_paragraph("合同金额：人民币叁万圆整（小写 3000 元）")
        t = doc.add_table(rows=1, cols=2)
        t.rows[0].cells[0].text = "合计"
        t.rows[0].cells[1].text = "１２３４元"
        doc.save(p)
        aj = os.path.join(d, "a.json")
        with open(aj, "w", encoding="utf-8") as f:
            json.dump({"lines": [], "pages": 1}, f)
        rep = os.path.join(d, "a_audit.md")
        sj = os.path.join(d, "a_sum.json")
        rc = audit.main([p, "--audit-json", aj, "--no-security-scan",
                         "--report", rep, "--summary-json", sj])
        self.assertEqual(rc, 1)                      # 有疑点就得让人看见
        with open(rep, encoding="utf-8") as f:
            md = f.read()
        self.assertIn("数字与编号需核对", md)
        self.assertIn("跳号", md)
        self.assertIn("30,000", md)                  # 大小写对不上，两个数都摊出来
        with open(sj, encoding="utf-8") as f:
            s = json.load(f)
        self.assertEqual(len(s["num_issues"]), 3)    # 跳号 + 金额 + 全角
        self.assertTrue(s["issues"])




# --------------------------------------------------------------------------- #
# 扫描质量体检
# --------------------------------------------------------------------------- #
def _synth_page(w=1000, h=1400, bg=252, ink=20, lines=16, blur=0, shadow=0.0):
    """合成一页"有字的纸"：一列小方块当字，不是实心长条。

    实心长条会让墨迹占比到 50%（真实公文 8~12%），Otsu 也就没有"字与底"的双峰，
    拿它当基线会把所有阈值都校准偏——第一版就栽在这里。
    """
    img = np.full((h, w), bg, dtype=np.uint8)
    top = int(h * 0.06)
    step = max(10, int(h * 0.058))        # 行距
    lh = max(6, int(step * 0.32))         # 字面高（12pt @150dpi 约 25px）
    cw = max(3, int(w * 0.009))           # 笔画宽（一个"字"的宽）
    pitch = max(cw + 3, int(w * 0.020))   # 字距
    for i in range(lines):
        y = top + i * step
        if y + lh >= h:
            break
        x = int(w * 0.10) + (0 if i % 3 else int(w * 0.04))
        xend = int(w * (0.86 if i % 4 else 0.62))
        while x + cw < xend:
            image_rect(img, (x, y, x + cw, y + lh), ink)
            x += pitch
    if blur:
        import cv2
        img = cv2.GaussianBlur(img, (0, 0), blur)
    if shadow:
        g = np.tile(np.linspace(1.0, 1.0 - shadow, w), (h, 1))
        img = np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)
    return np.repeat(img[:, :, None], 3, axis=2)


def image_rect(img, rect, val):
    x0, y0, x1, y1 = rect
    img[max(0, y0):y1, max(0, x0):x1] = val


class TestPageQuality(unittest.TestCase):
    """体检只量不修：指标要能把"清晰""虚""暗""空白"分开，不能全报同一种病。

    误报比漏报更伤：用户第一次看到"扫描质量差"就去重扫，结果原件是好的，
    以后这个提示就没人信了。所以每类毛病都要有对照样本。
    """

    def test_clean_page_is_ok(self):
        m = page_quality.measure(_synth_page(), dpi=150)
        g = page_quality.grade(m, dpi_eff=300)
        self.assertEqual(g["level"], "ok", g["reasons"])

    def test_blank_page_not_reported_as_faint_ink(self):
        """空白页 Otsu 会把一半像素判成墨（实测 77%），不能顺着报成"墨色太淡"。"""
        img = np.full((800, 600, 3), 250, dtype=np.uint8)
        m = page_quality.measure(img, dpi=150)
        g = page_quality.grade(m, dpi_eff=300)
        self.assertEqual(g["level"], "blank")
        self.assertIn("几乎没有字", g["reasons"][0])

    def test_low_resolution_is_bad_and_says_rescan(self):
        m = page_quality.measure(_synth_page(), dpi=150)
        g = page_quality.grade(m, dpi_eff=120)
        self.assertEqual(g["level"], "bad")
        self.assertTrue(any("120dpi" in r for r in g["reasons"]))
        self.assertTrue(any("重扫" in h for h in g["hints"]))

    def test_blur_widens_edge_not_just_darkens(self):
        sharp = page_quality.measure(_synth_page(), dpi=150)
        blur = page_quality.measure(_synth_page(blur=6.0), dpi=150)
        self.assertGreater(blur["edge_w"], sharp["edge_w"] * 1.8)
        g = page_quality.grade(blur, dpi_eff=300)
        self.assertIn("虚", "".join(g["reasons"]))

    def test_shadow_is_measured_on_the_raw_page(self):
        """阴影是"原图暗"，平场校正会把暗抹平——所以它必须在原图上量。"""
        m = page_quality.measure(_synth_page(shadow=0.45), dpi=150)
        self.assertGreater(m["shadow"], 55)
        g = page_quality.grade(m, dpi_eff=300)
        self.assertTrue(any("明暗" in r or "不均" in r for r in g["reasons"]))

    def test_flat_field_keeps_ink_ratio_sane(self):
        """有阴影时全局 Otsu 会把暗侧整片判成墨，墨迹占比虚高。"""
        m = page_quality.measure(_synth_page(shadow=0.45), dpi=150)
        self.assertLess(m["ink"], 0.10)

    def test_skew_is_reported_without_being_corrected(self):
        import cv2
        img = _synth_page()
        rot = cv2.warpAffine(img, cv2.getRotationMatrix2D(
            (img.shape[1] / 2, img.shape[0] / 2), 2.6, 1.0),
            (img.shape[1], img.shape[0]), borderValue=(252, 252, 252))
        m = page_quality.measure(rot, dpi=150)
        g = page_quality.grade(m, dpi_eff=300)
        self.assertTrue(abs(m["skew"]) > 1.2, m.get("skew"))
        self.assertTrue(any("歪" in r for r in g["reasons"]))

    def test_summary_advice_is_specific(self):
        rows = [
            {"page": 1, "level": "ok"},
            {"page": 2, "level": "bad"},
            {"page": 3, "level": "blank"},
        ]
        s = page_quality.summarize(rows)
        self.assertEqual((s["ok"], s["bad"], s["blank"]), (1, 1, 1))
        self.assertIn("第 2 页", s["advice"])
        self.assertIn("这页重扫", s["advice"])     # 一页就不要说"这几页"
        self.assertIn("空白页", s["advice"])

    def test_one_bad_page_never_says_pages_plural(self):
        s = page_quality.summarize([{"page": 7, "level": "bad"}])
        self.assertIn("先把这页重扫", s["advice"])


def _img_pdf(path, img, dpi):
    import cv2
    import fitz
    h, w = img.shape[:2]
    doc = fitz.open()
    page = doc.new_page(width=w * 72.0 / dpi, height=h * 72.0 / dpi)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert ok
    page.insert_image(page.rect, stream=buf.tobytes())
    doc.save(path)
    doc.close()


class TestPageQualityPdf(unittest.TestCase):
    """PDF 侧的 dpi_eff 与整页体检：150dpi 的底图，渲染成 300 也长不出细节。"""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)

    def test_effective_dpi_read_from_embedded_image(self):
        big = _synth_page(1654, 2339)          # A4@200dpi 的像素量
        p = os.path.join(self.d, "a.pdf")
        _img_pdf(p, big, 200)
        r = page_quality.check_pdf(p, dpi=120)
        self.assertEqual(r["pages"][0]["dpi_eff"], 200.0)
        self.assertFalse(r["pages"][0]["vector"])

    def test_low_dpi_pdf_landes_bad(self):
        small = _synth_page(992, 1403)         # A4 只放 120dpi
        p = os.path.join(self.d, "b.pdf")
        _img_pdf(p, small, 120)
        r = page_quality.check_pdf(p, dpi=120)
        self.assertEqual(r["pages"][0]["level"], "bad")
        self.assertTrue(any("120dpi" in x for x in r["pages"][0]["reasons"]))
        self.assertIn("重扫", r["summary"]["advice"])

    def test_vector_pdf_is_not_judged_as_blurry(self):
        """电子版 PDF 没有嵌入图，不该按"扫描件糊"去劝人重扫。"""
        import fitz
        p = os.path.join(self.d, "c.pdf")
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)
        page.insert_text((80, 100), "Test vector page", fontname="helv", fontsize=16)
        doc.save(p)
        doc.close()
        r = page_quality.check_pdf(p, dpi=120)
        self.assertTrue(r["pages"][0]["vector"])
        self.assertEqual(r["pages"][0]["level"], "ok")


class TestLayoutProfile(unittest.TestCase):
    """同批文件的版式指纹：只比版面量（纸张/版心/字号/框线/行数），不比内容。"""

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)

    def _text_pdf(self, name, font=12.0, margin=80.0, table=True):
        import fitz
        p = os.path.join(self.d, name)
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)
        y = margin + 20
        for i in range(14):
            page.insert_text((margin, y), "Sample text line %02d" % i,
                             fontname="helv", fontsize=font)
            y += font * 2.0
        if table:
            for r in range(4):
                page.draw_line((margin, 700 + r * 20), (520, 700 + r * 20), width=0.8)
        doc.save(p)
        doc.close()
        return p

    def test_text_pdf_fingerprint(self):
        fp = layout_profile.fingerprint(self._text_pdf("a.pdf"))
        self.assertEqual(fp["source"], "text")
        self.assertAlmostEqual(fp["size_pt"][0], 595.0, delta=1)
        self.assertAlmostEqual(fp["main_font"], 12.0, delta=0.6)
        self.assertTrue(fp["ruled"])
        self.assertTrue(fp["body_pt"])

    def test_same_layout_scores_high(self):
        a = layout_profile.fingerprint(self._text_pdf("a.pdf"))
        b = layout_profile.fingerprint(self._text_pdf("b.pdf"))
        self.assertGreaterEqual(layout_profile.similarity(a, b), 0.95)

    def test_different_font_scores_lower(self):
        a = layout_profile.fingerprint(self._text_pdf("a.pdf", font=12.0))
        c = layout_profile.fingerprint(self._text_pdf("c.pdf", font=19.0, margin=110.0))
        self.assertLess(layout_profile.similarity(a, c), 0.86)

    def test_scan_pdf_gets_body_from_image(self):
        """扫描件没有文本层：只读 text blocks 会得到空指纹，两份同批扫描件反而"不像"。"""
        p = os.path.join(self.d, "s.pdf")
        _img_pdf(p, _synth_page(1654, 2339), 200)
        fp = layout_profile.fingerprint(p)
        self.assertEqual(fp["source"], "scan")
        self.assertTrue(fp["body_pt"])
        self.assertGreater(fp["rows_per_page"], 5)
        self.assertEqual(fp["dpi_eff"], 200.0)

    def test_two_scans_of_same_layout_match(self):
        p1 = os.path.join(self.d, "s1.pdf")
        p2 = os.path.join(self.d, "s2.pdf")
        _img_pdf(p1, _synth_page(1654, 2339), 200)
        _img_pdf(p2, _synth_page(992, 1403), 120)     # 同版式、不同 dpi
        self.assertGreaterEqual(
            layout_profile.similarity(layout_profile.fingerprint(p1),
                                      layout_profile.fingerprint(p2)), 0.86)

    def test_describe_scan_does_not_claim_ruled_table(self):
        p = os.path.join(self.d, "s.pdf")
        _img_pdf(p, _synth_page(1000, 1400), 150)
        txt = layout_profile.describe(layout_profile.fingerprint(p))
        self.assertNotIn("框线表", txt)
        self.assertIn("墨迹范围", txt)

    def test_carry_opts_skips_defaults(self):
        """全默认的判定抄过去什么也没改变，不该出现在"沿用"里骗人。"""
        default = {"table_mode": "auto", "table_pages": "", "borderless": True, "deskew": "auto"}
        self.assertEqual(layout_profile.carry_opts({}, default), {})
        mixed = {"table_mode": "full", "table_pages": "3-4", "borderless": False, "deskew": "auto"}
        self.assertEqual(layout_profile.carry_opts({}, mixed),
                         {"table_mode": "full", "table_pages": "3-4", "borderless": False})


class TestIssueFolds(unittest.TestCase):
    """糊页的疑点先折起来：19 行噪音会把该看的那 3 行挤出屏幕。

    但折叠只是"摆放"，不是"不算"——胶囊上的待核数一处不少，
    否则等于替人把没看的条目划掉了。
    """

    def _handler(self):
        import server

        class FakeH:
            out = None

            def _json(self, obj, code=200):
                self.out = obj
                return obj

            def _err(self, msg, code=400):
                self.out = {"ok": False, "error": msg, "code": code}
                return self.out

        return server, FakeH()

    def _job(self, lines, quality=None):
        import json
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        with open(os.path.join(d, "base.json"), "w", encoding="utf-8") as f:
            json.dump({"lines": lines, "paragraphs": []}, f, ensure_ascii=False)
        if quality is not None:
            with open(os.path.join(d, "page_quality.json"), "w", encoding="utf-8") as f:
                json.dump({"pages": quality, "summary": {}}, f, ensure_ascii=False)
        return type("J", (), {"base": os.path.join(d, "base.json"),
                              "blocks": os.path.join(d, "blocks.json"),
                              "edits": os.path.join(d, "edits.json"),
                              "quality": os.path.join(d, "page_quality.json"),
                              "dir": d})()

    def _lines(self, page, n, y0=100):
        return [{"page": page, "text": "第%d行" % i, "score": 0.5,
                 "box": [10, y0 + i * 30, 300, y0 + i * 30 + 20]} for i in range(n)]

    def test_bad_page_is_folded_but_still_counted(self):
        server, h = self._handler()
        job = self._job(self._lines(1, 1) + self._lines(3, 4),
                        quality=[{"page": 1, "level": "ok"},
                                 {"page": 3, "level": "bad",
                                  "reasons": ["120dpi，字边糊成一片"],
                                  "hints": ["找原件按 300dpi 重扫这一页"]}])
        out = server.Handler._issues(h, job)
        self.assertEqual(out["counts"]["total"], 5)
        self.assertEqual(out["counts"]["open"], 5)      # 折叠不改条数
        self.assertEqual(out["counts"]["folded"], 4)
        self.assertEqual(len(out["folds"]), 1)
        f = out["folds"][0]
        self.assertEqual((f["level"], f["pages"], f["count"], f["open"]),
                         ("bad", [3], 4, 4))
        self.assertIn("120dpi", f["why"])
        self.assertIn("300dpi", f["hint"])

    def test_blank_page_folds_with_its_own_reason(self):
        server, h = self._handler()
        job = self._job(self._lines(2, 2) + self._lines(5, 1),
                        quality=[{"page": 2, "level": "ok"},
                                 {"page": 5, "level": "blank", "reasons": ["几乎没有字"]}])
        f = server.Handler._issues(h, job)["folds"][0]
        self.assertEqual((f["level"], f["pages"]), ("blank", [5]))

    def test_fully_acked_bad_page_is_not_folded(self):
        """全核过了就不折：那是人的核对记录，收起来等于把他做过的事藏了。"""
        server, h = self._handler()
        job = self._job(self._lines(3, 2),
                        quality=[{"page": 3, "level": "bad", "reasons": ["糊"]}])
        keys = [it["key"] for it in server.Handler._issues(h, job)["items"]]
        server.Handler._ack_issues(h, job, {"keys": keys, "ack": True})
        out = server.Handler._issues(h, job)
        self.assertEqual(out["folds"], [])
        self.assertEqual(out["counts"]["folded"], 0)
        self.assertEqual(out["counts"]["total"], 2)      # 条数照旧，只是不折

    def test_no_quality_file_degrades_to_flat_list(self):
        """老任务没有体检文件：清单照原样铺开，不能因此少报一条。"""
        server, h = self._handler()
        out = server.Handler._issues(h, self._job(self._lines(3, 3)))
        self.assertEqual(out["folds"], [])
        self.assertEqual(out["counts"]["total"], 3)

    def test_frontend_folds_but_keeps_counts(self):
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertIn("function foldState", html)
        self.assertIn("if (hidden.has(it.page)) return;", html)   # 收着的那几页不逐条摆
        # 「全部标为已核」不碰收着的条目：人没看见就替人勾，等于替他走过场
        self.assertIn("!hidden.has(x.page)", html)
        self.assertIn("S.foldOpen", html)
        # 重画面板会把按下的按钮摘掉，摘掉的节点不能被当成"点在外头"而关掉面板
        self.assertIn("e.target.isConnected", html)

    def test_index_html_is_served_no_cache(self):
        """单文件前端按启发式缓存，改完刷新还是旧的——人只会说"我这儿没有那个按钮"。"""
        with open(os.path.join(ROOT, "app", "server.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn('os.path.join(WEB_DIR, "index.html"), no_cache=True', src)
        self.assertIn('"Cache-Control", "no-store, must-revalidate"', src)


class TestPortGuard(unittest.TestCase):
    """启动前必须探端口：allow_reuse_address 会让两个进程同时绑同一端口。

    那种情形下请求随机落到其中一个，表现是"改了代码没生效"，
    或者后台命令跑了几分钟才退出 1，都不像端口冲突——所以宁可先探再启。
    """

    def test_busy_port_detected(self):
        import socket
        import server
        s = socket.socket()
        self.addCleanup(s.close)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        self.assertTrue(server._port_busy("127.0.0.1", port))

    def test_free_port_not_reported_busy(self):
        import socket
        import server
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()                      # 放开后应判为空闲
        self.assertFalse(server._port_busy("127.0.0.1", port))

    def test_main_exits_with_hint_when_busy(self):
        import contextlib
        import io
        import socket
        import server
        s = socket.socket()
        self.addCleanup(s.close)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        buf = io.StringIO()
        argv = sys.argv[:]
        sys.argv = ["server.py", "--port", str(port)]
        try:
            with contextlib.redirect_stdout(buf):
                rc = server.main()
        finally:
            sys.argv = argv
        self.assertEqual(rc, 2)
        self.assertIn("已经有工作台在跑", buf.getvalue())


class TestQualityApi(unittest.TestCase):
    """体检要落盘、单页重查要并回整篇、坏文件不能把任务带崩。"""

    def _job(self, pdf):
        import json
        d = os.path.dirname(pdf)
        j = type("J", (), {
            "pdf_path": pdf, "dir": d,
            "quality": os.path.join(d, "page_quality.json"),
            "logs": [],
            "log": lambda self, m: self.logs.append(m),
        })()
        return j

    def test_check_writes_file_and_merges_single_page(self):
        import json
        import server
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        p = os.path.join(d, "a.pdf")
        img = _synth_page(992, 1403)
        import cv2
        doc_imgs = [img, _synth_page(992, 1403, lines=4)]
        import fitz
        out = fitz.open()
        for im in doc_imgs:
            page = out.new_page(width=595, height=842)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            page.insert_image(page.rect, stream=buf.tobytes())
        out.save(p)
        out.close()
        job = self._job(p)
        r1 = server._quality_check(job)
        self.assertEqual(len(r1["pages"]), 2)
        self.assertTrue(os.path.isfile(job.quality))
        # 单页重查：只算第 1 页，但整篇两页的结论都要在
        r2 = server._quality_check(job, pages=[1])
        self.assertEqual([x["page"] for x in r2["pages"]], [1, 2])
        self.assertEqual(server._quality_summary(job.quality)["total"], 2)
        with open(job.quality, encoding="utf-8") as f:
            self.assertIn("summary", json.load(f))

    def test_missing_pdf_does_not_raise(self):
        """原件不在只记一行日志、不抛也不写盘（写盘就把上次结论覆盖了）。"""
        import server
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        job = self._job(os.path.join(d, "nope.pdf"))
        self.assertEqual(server._quality_check(job), {})
        self.assertFalse(os.path.isfile(job.quality))
        self.assertTrue(any("保留上次结论" in x for x in job.logs))


# --------------------------------------------------------------------------- #
# 能力边界：认不了的要明说
# --------------------------------------------------------------------------- #
_LW, _LH = 1240, 1754          # A4 @150dpi


def _blank():
    return np.full((_LH, _LW), 250, dtype=np.uint8)


def _horiz_text():
    """横排：字宽≈格宽、行距大（真实公文汉字的排布）。
    字距按 3px 画会让列方向凭空多出大片空白，横排页反而被判成竖排——
    第一版就栽在这里，所以这组样本必须按真实字距造。"""
    img = _blank()
    for i in range(30):
        y = 120 + i * 42
        if y + 26 >= _LH - 100:
            break
        x = 110 + (0 if i % 4 else 54)
        while x + 24 < _LW - 110:
            img[y:y + 26, x:x + 24] = 25
            x += 27
    return img


def _vert_text():
    """竖排：列距≈行距，字在列内紧排（古籍/竖排公文）。"""
    img = _blank()
    for j in range(24):
        x = _LW - 120 - j * 44
        if x - 24 <= 100:
            break
        y = 120
        while y + 26 < _LH - 110:
            img[y:y + 26, x - 24:x] = 25
            y += 28
    return img


def _table_page():
    img = _blank()
    x0, x1, y0, y1 = 110, _LW - 110, 200, 900
    for y in range(y0, y1 + 1, 46):
        img[y:y + 2, x0:x1] = 40
    for x in range(x0, x1 + 1, 150):
        img[y0:y1, x:x + 2] = 40
    for ri, y in enumerate(range(y0, y1, 46)):
        for xi in range(x0, x1, 150):
            img[y + 12:y + 34, xi + 12:xi + 128] = 30
    return img


def _scan_pdf(path, gray, dpi=150):
    import cv2
    import fitz
    doc = fitz.open()
    page = doc.new_page(width=_LW * 72.0 / dpi, height=_LH * 72.0 / dpi)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    assert ok
    page.insert_image(page.rect, stream=buf.tobytes())
    doc.save(path)
    doc.close()
    return path


class TestPageLimits(unittest.TestCase):
    """认不了 vs 糊了：这是两件事。

    误报的代价是提示没人信，漏报的代价是稿子看着干净却缺了一整块。
    所以每条判据都要有正反对照：横排不能被说成竖排，表格页不能被说成竖排，
    图上压着字、整页扫描也不能被说成"图里的字没进来"。
    """

    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d, True)

    def _vertical_kinds(self, gray):
        p = _scan_pdf(os.path.join(self.d, "s.pdf"), gray)
        r = page_limits.analyze(p)
        return [k for row in r["pages"] for k in row["kinds"]]

    def test_horizontal_scan_not_called_vertical(self):
        self.assertNotIn("vertical", self._vertical_kinds(_horiz_text()))

    def test_vertical_scan_detected(self):
        """竖排页的行/列空隙结构和横排正好相反，这是唯一可靠的图像判据。"""
        self.assertIn("vertical", self._vertical_kinds(_vert_text()))

    def test_table_page_not_called_vertical(self):
        """表格页的列间空白不说明竖排：有长横线就当表格页排除掉。"""
        self.assertNotIn("vertical", self._vertical_kinds(_table_page()))

    def _vector_pdf(self, over_text, ratio=0.30, full_page=False):
        import cv2
        import fitz
        p = os.path.join(self.d, "v_%d_%.2f.pdf" % (over_text, ratio))
        doc = fitz.open()
        page = doc.new_page(width=595, height=842)
        for i in range(10):
            page.insert_text((80, 90 + i * 22), "Vector body line %02d" % i,
                             fontname="helv", fontsize=11)
        feats = np.full((700, 900), 245, dtype=np.uint8)
        for i in range(12):
            feats[40 + i * 44:66 + i * 44, 40:860:27] = 30
        ok, buf = cv2.imencode(".png", cv2.cvtColor(feats, cv2.COLOR_GRAY2BGR))
        rect = page.rect if full_page else fitz.Rect(
            80, 400, 80 + (ratio * page.rect.width * page.rect.height) ** 0.5, 700)
        page.insert_image(rect, stream=buf.tobytes())
        if over_text:
            page.insert_text((rect.x0 + 12, rect.y0 + 34), "caption inside image area",
                             fontname="helv", fontsize=11)
        doc.save(p)
        doc.close()
        return p

    def test_image_without_text_layer_flagged(self):
        """矢量页上那块 30% 的图，文本层没字 → 转换后这块是空的，必须说。"""
        kinds = [k for row in page_limits.analyze(self._vector_pdf(False))["pages"]
                 for k in row["kinds"]]
        self.assertIn("imgtext", kinds)

    def test_image_with_caption_not_flagged(self):
        """图上本来就有字（说明文字压在区域内）就不算漏——不然每张插图都会报。"""
        kinds = [k for row in page_limits.analyze(self._vector_pdf(True))["pages"]
                 for k in row["kinds"]]
        self.assertNotIn("imgtext", kinds)

    def test_full_page_scan_not_called_image_text(self):
        """整页一张图是扫描件，本来就是本流程要 OCR 的对象，不是"漏了一块"。"""
        kinds = [k for row in page_limits.analyze(self._vector_pdf(False, full_page=True))["pages"]
                 for k in row["kinds"]]
        self.assertNotIn("imgtext", kinds)

    def test_formula_line_judged(self):
        for s in ("150÷3=50", "P=UI=220×0.5=110W", "x²-3x+2=0", "1/2+1/3"):
            self.assertTrue(page_limits.looks_like_formula(s), s)
        # 尺寸、日期、区间都带符号，但都不是算式——报了就是拿无关提醒换掉可信度
        for s in ("规格：120×80×60mm", "（一）120×80×60mm", "2026-12-15",
                  "5%-10%", "±0.5mm", "合计：¥1,234.50 元", "正文很好"):
            self.assertFalse(page_limits.looks_like_formula(s), s)

    def test_formula_rows_from_paragraphs(self):
        """算式行来自已识别文本：表格行拼起来看，落在那页就报那页。"""
        paras = [{"page": 2, "text": "正文一段"}, {"page": 2, "text": "S=πr²=3.14×4=12.56"},
                 {"page": 3, "text": "规格：120×80×60mm"}]
        p = os.path.join(self.d, "f.pdf")
        import fitz
        doc = fitz.open()
        doc.insert_pdf(fitz.open(_scan_pdf(os.path.join(self.d, "f1.pdf"), _horiz_text())))
        doc.insert_pdf(fitz.open(_scan_pdf(os.path.join(self.d, "f2.pdf"), _horiz_text())))
        doc.save(p)
        doc.close()
        r = page_limits.analyze(p, paragraphs=paras)
        row = [x for x in r["pages"] if x["page"] == 2]
        self.assertTrue(row and "formula" in row[0]["kinds"])
        self.assertNotIn(3, [x["page"] for x in r["pages"]])

    def test_summary_says_pages_and_kinds(self):
        r = page_limits.summarize([{"page": 3, "kinds": ["vertical"]},
                                   {"page": 7, "kinds": ["imgtext"]}])
        self.assertEqual(r["total"], 2)
        self.assertIn("3、7", r["advice"])
        self.assertIn("竖排", r["advice"])
        self.assertEqual(page_limits.summarize([])["total"], 0)

    def test_missing_pdf_does_not_raise(self):
        """打不开原 PDF 返回空，而不是"没发现问题"——后者等于发空白通行证。"""
        r = page_limits.analyze(os.path.join(self.d, "nope.pdf"))
        self.assertEqual(r, {})

    def test_none_path_is_not_a_pass(self):
        """`fitz.open(None)` 不报错，会给一个 0 页空文档——最容易漏的假通行证。

        路径是 None 时若一路走到 pages: []，长得和"查过没发现"一模一样，
        于是"原件不在"被写成"没问题"，还会落盘。
        """
        self.assertEqual(page_limits.analyze(None), {})
        self.assertEqual(page_limits.analyze(""), {})

    def test_zero_page_pdf_is_not_a_pass(self):
        """0 页文档只有 `fitz.open(None)` 造得出来（PyMuPDF 不让存 0 页），
        所以这里替掉 fitz 模块，专测那道 total<=0 的闸。"""
        import sys
        import fitz as real
        p = _scan_pdf(os.path.join(self.d, "one.pdf"), _horiz_text())

        class _Empty:
            page_count = 0
            def close(self):
                pass

        class _Fitz:
            @staticmethod
            def open(*a, **k):
                return _Empty()

        old = sys.modules.get("fitz")
        sys.modules["fitz"] = _Fitz
        self.addCleanup(sys.modules.__setitem__, "fitz", old or real)
        self.assertEqual(page_limits.analyze(p), {})

    def test_summary_separates_checked_from_found(self):
        """total 是有问题的页数，checked 是受检页数：0 和 0 不是一回事。"""
        s = page_limits.summarize([], checked=30)
        self.assertEqual(s["total"], 0)
        self.assertEqual(s["checked"], 30)
        self.assertIn("查了 30 页", s["advice"])
        s0 = page_limits.summarize([], checked=0)
        self.assertIn("没检查任何页", s0["advice"])
        self.assertNotIn("没发现", s0["advice"])

    def test_quality_none_path_returns_empty(self):
        """体检同理：空路径不能返回"没有可体检的页面"这种非空结论。"""
        self.assertEqual(page_quality.check_pdf(None), {})

    def test_quality_empty_result_does_not_overwrite(self):
        """拿不到原件时，上次的好体检不能被一份空结论覆盖。"""
        import server
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        p = _scan_pdf(os.path.join(d, "q.pdf"), _horiz_text())
        q = os.path.join(d, "page_quality.json")
        job = type("J", (), {
            "pdf_path": p, "dir": d, "quality": q,
            "logs": [], "log": lambda self, m: self.logs.append(m),
        })()
        self.assertTrue(server._quality_check(job).get("pages"))
        with open(q, encoding="utf-8") as f:
            before = f.read()
        os.remove(p)                        # 原件没了
        self.assertEqual(server._quality_check(job), {})
        with open(q, encoding="utf-8") as f:
            self.assertEqual(f.read(), before)
        self.assertTrue(any("保留上次结论" in x for x in job.logs))

    def test_server_writes_and_reads_back(self):
        """落盘 + 读回；原 PDF 没了必须返回 {}，不能把"查不了"当"没问题"。"""
        import server
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        p = _scan_pdf(os.path.join(d, "v.pdf"), _vert_text())
        # 用替身而不是真 Job：真 Job 会在 work/ 下建目录，测试不许留垃圾
        job = type("J", (), {
            "pdf_path": p, "dir": d,
            "limits": os.path.join(d, "page_limits.json"),
            "logs": [], "log": lambda self, m: self.logs.append(m),
        })()
        res = server._limits_check(job)
        self.assertEqual(len(res["pages"]), 1)
        self.assertTrue(os.path.isfile(job.limits))
        self.assertEqual(server._limits_summary(job.limits)["total"], 1)
        os.remove(p)
        self.assertEqual(server._limits_check(job), {})
        self.assertTrue(any("没能检查" in x for x in job.logs))

    def test_frontend_shows_badge_independent_of_quality(self):
        """页质全绿而这里有内容，才是最该看的情形：徽章不能挂在体检结果下面。"""
        with open(os.path.join(ROOT, "app", "web", "index.html"), encoding="utf-8") as f:
            html = f.read()
        self.assertIn('id="capBadge"', html)
        self.assertIn("loadLimits()", html)
        self.assertIn("function renderCapBadge", html)
        # 换任务要清：不能拿上一份的"管不了"说这一份
        self.assertIn("S.limits = null;", html)
        # 文案必须点明"重扫没用"，否则人会去重扫一遍再来问为什么没变
        self.assertIn("重扫也没用", html)


class TestOrient(unittest.TestCase):
    """整页方向校正（判据借鉴 Snap2Excel-PP，阈值按本机 PP-OCRv6 实测重定）。

    每条门控都要有正反对照：倒置/侧放的页要转，正立页零改动，竖排页不能当侧放页转掉，
    证据不够时宁可不动——转错方向比不转更糟（把好好的页转成乱码）。
    """

    @staticmethod
    def _fake_ocr(nh=0, nv=0):
        """只回检测结果；同时模拟 RapidOCR 把 use_det/use_cls/use_rec 写回实例的行为。"""
        boxes = []
        for i in range(nh):
            x = 20 + i * 55
            boxes.append([[x, 20], [x + 48, 20], [x + 48, 40], [x, 40]])       # 横框 48x20
        for i in range(nv):
            x = 20 + i * 55
            boxes.append([[x, 100], [x + 20, 100], [x + 20, 180], [x, 180]])   # 竖框 20x80
        arr = np.array(boxes, dtype=np.float32).reshape(len(boxes), 4, 2)
        sc = [0.9] * len(boxes)

        class F:
            use_det = use_cls = use_rec = True
            calls = 0

            def __call__(self, img, use_det=None, use_cls=None, use_rec=None, **kw):
                F.calls += 1
                if use_det is not None:
                    self.use_det = use_det
                if use_cls is not None:
                    self.use_cls = use_cls
                if use_rec is not None:
                    self.use_rec = use_rec
                return type("O", (), {"boxes": arr, "scores": sc})()

        return F()

    def _detect(self, fake, probe_map):
        img = np.full((900, 700, 3), 255, np.uint8)
        seen = []

        def probe(ocr, im, bx, rot, w, h, **kw):
            seen.append(rot)
            return probe_map[rot]

        with mock.patch.object(orient, "_probe", side_effect=probe):
            rot, info = orient.detect(img, fake)
        return rot, info, seen

    def test_map_box_roundtrip_all_quarters(self):
        for rot in (0, 90, 180, 270):
            for box in ([1, 2, 5, 4], [0, 0, 3, 6]):
                got = orient.unmap_box(orient.map_box(box, rot, 10, 6), rot, 10, 6)
                self.assertEqual(got, [float(v) for v in box])

    def test_rotate_quarter_is_clockwise_and_lossless(self):
        img = np.arange(6 * 10 * 3, dtype=np.uint8).reshape(6, 10, 3)
        r = orient.rotate_quarter(img, 90)
        self.assertEqual(r.shape, (10, 6, 3))                 # 宽高交换
        self.assertTrue(np.array_equal(r[0, 5], img[0, 0]))   # 左上角 -> 右上角（顺时针）
        for rot in (90, 180, 270):
            back = orient.rotate_quarter(orient.rotate_quarter(img, rot), 360 - rot)
            self.assertTrue(np.array_equal(back, img))

    def test_upright_page_is_left_alone_and_180_not_probed(self):
        fake = self._fake_ocr(nh=10)
        rot, info, seen = self._detect(fake, {0: 0.99, 180: 0.41})
        self.assertEqual(rot, 0)
        # base 已 0.99，候选不可能高出 0.12：不必再花一次试读去试 180
        self.assertEqual(seen, [0])
        # 探方向借的是共享引擎：三个开关必须原样还回去
        self.assertEqual((fake.use_det, fake.use_cls, fake.use_rec), (True, True, True))

    def test_upside_down_page_is_turned_180(self):
        fake = self._fake_ocr(nh=10)
        rot, info, seen = self._detect(fake, {0: 0.41, 180: 0.99})
        self.assertEqual(rot, 180)
        self.assertEqual(seen, [0, 180])

    def test_sideways_page_picks_better_of_90_270(self):
        rot, _, seen = self._detect(self._fake_ocr(nv=10), {0: 0.35, 90: 0.31, 270: 0.98})
        self.assertEqual(rot, 270)
        self.assertEqual(seen, [0, 90, 270])
        rot2, _, _ = self._detect(self._fake_ocr(nv=10), {0: 0.30, 90: 0.97, 270: 0.28})
        self.assertEqual(rot2, 90)

    def test_vertical_text_page_is_not_rotated(self):
        """竖排行文也是竖框，但转向之后读得更差——不能把竖排古籍当侧放页转掉。"""
        rot, _, _ = self._detect(self._fake_ocr(nv=10), {0: 0.72, 90: 0.55, 270: 0.50})
        self.assertEqual(rot, 0)

    def test_weak_evidence_does_not_rotate(self):
        """增益不到门槛（绝对 +0.12 / 相对 1.5 倍 / 候选至少 0.80）都不转。"""
        rot, _, _ = self._detect(self._fake_ocr(nh=10), {0: 0.42, 180: 0.52})   # 只高 0.10
        self.assertEqual(rot, 0)
        rot, _, _ = self._detect(self._fake_ocr(nh=10), {0: 0.30, 180: 0.44})   # 1.47 倍
        self.assertEqual(rot, 0)
        rot, _, _ = self._detect(self._fake_ocr(nh=10), {0: 0.20, 180: 0.70})   # 候选不到 0.80
        self.assertEqual(rot, 0)

    def test_ambiguous_or_sparse_pages_are_not_judged(self):
        # 一半横一半竖（图文混排/表格）：不判，连试读都不做
        rot, _, seen = self._detect(self._fake_ocr(nh=5, nv=5), {0: 0.99, 180: 0.2})
        self.assertEqual((rot, seen), (0, []))
        # 框太少（空白页/纯图页）：不判
        rot, _, seen = self._detect(self._fake_ocr(nh=3), {0: 0.99})
        self.assertEqual((rot, seen), (0, []))

    def test_mode_off_skips_engine(self):
        fake = self._fake_ocr(nh=10)
        img = np.full((900, 700, 3), 255, np.uint8)
        rot, info = orient.detect(img, fake, mode="off")
        self.assertEqual((rot, fake.calls), (0, 0))

    def test_probe_reads_in_rotated_frame_and_restores_engine(self):
        """试读要在"转过"的图里裁框：0° 裁出横条，90° 同一个框应变成竖条。"""
        shapes = []

        class R:
            use_det = use_cls = use_rec = True

            def __call__(self, img, use_det=None, use_cls=None, use_rec=None, **kw):
                shapes.append(img.shape[:2])
                if use_det is not None:
                    self.use_det = use_det
                if use_cls is not None:
                    self.use_cls = use_cls
                if use_rec is not None:
                    self.use_rec = use_rec
                return type("O", (), {"txts": ("ab",), "scores": (0.8,)})()

        r = R()
        img = np.full((100, 200, 3), 255, np.uint8)
        boxes = [[10, 10, 110, 30]]            # 横框 100x20
        self.assertAlmostEqual(orient._probe(r, img, boxes, 0, 200, 100), 0.8)
        self.assertAlmostEqual(orient._probe(r, img, boxes, 90, 200, 100), 0.8)
        self.assertGreater(shapes[0][1], shapes[0][0])    # 0° 裁出横条（宽 > 高）
        self.assertGreater(shapes[1][0], shapes[1][1])    # 90° 框跟着转成竖条（高 > 宽）
        self.assertEqual((r.use_det, r.use_cls, r.use_rec), (True, True, True))

    def test_probe_counts_blank_recognition_as_zero(self):
        class E:
            use_det = use_cls = use_rec = True

            def __call__(self, img, **kw):
                return type("O", (), {"txts": ("",), "scores": (0.99,)})()

        img = np.full((100, 200, 3), 255, np.uint8)
        self.assertEqual(orient._probe(E(), img, [[10, 10, 110, 30]], 0, 200, 100), 0.0)

    # ---------------------------------------------------------------- 接线
    def test_cache_tag_and_page_cache_carry_orientation(self):
        ns = type("A", (), dict(dpi=300, table_mode="auto", no_borderless=False,
                                fast_ocr=False, retry_low_score=0.9,
                                ocr_strategy="rapidocr", table_strategy="auto",
                                deskew="auto", orient="auto"))()
        t_auto = P._cache_tag(ns)
        self.assertTrue(t_auto.startswith("v5-"))
        self.assertIn("-orauto", t_auto)
        ns.orient = "off"
        self.assertNotEqual(t_auto, P._cache_tag(ns))
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        P._save_page_cache(d, 0, "t", [line("第一行文字", 10, 20, 300, 60)], [],
                           rot=90, skew=-1.5)
        ls, ts, rot, skew = P._load_page_cache(d, 0, "t")
        self.assertEqual((rot, round(skew, 2), ls[0].text), (90, -1.5, "第一行文字"))

    def test_preprocess_forced_rot_rotates_and_skips_engine(self):
        """retry 那一遍沿用首遍结论：forced_rot 给定就转图、且不再调引擎探方向。"""
        import fitz
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        p = _scan_pdf(os.path.join(d, "o.pdf"), _blank())
        with fitz.open(p) as doc:
            page = doc[0]

            class Boom:
                def __call__(self, *a, **kw):
                    raise AssertionError("forced_rot 不该再探方向")

            img, ph, pw, regs, skew, rot = P._preprocess_page(
                page, 0, False, 100, "off", ocr=Boom(), forced_rot=90)
        self.assertEqual(rot, 90)
        self.assertGreater(pw, ph)      # 原页竖版，顺时针转 90 后宽高交换

    def test_service_rot_plumbing(self):
        """预览/叠加层/框选/体检/能力边界都要按同一套 rots 摆正，不能各转各的。"""
        import json
        import server
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        p = _scan_pdf(os.path.join(d, "s.pdf"), _blank())
        basep = os.path.join(d, "base.json")
        with open(basep, "w", encoding="utf-8") as f:
            json.dump({"rots": {"1": 90}, "skews": {"1": 0.0}, "lines": [], "tables": []}, f)
        job = type("J", (), {"base": basep, "pdf_path": p, "dir": d, "_base_cache": None})()

        h = server.Handler.__new__(server.Handler)
        h._json = lambda obj, code=200: obj
        h._err = lambda msg, code=400: {"ok": False, "error": msg, "code": code}
        h._file = lambda path: path

        # 叠加层：宽高必须跟着换，否则 SVG viewBox 和预览图对不上
        out = server.Handler._layout(h, job, 1)
        self.assertEqual(out["rot"], 90)
        self.assertGreater(out["w"], out["h"])

        # 预览：转过的页存成横版，且缓存名带 _r90（转换中请求过的未转旧图不会被复用）
        server.JOBS["_t_rot"] = job
        self.addCleanup(server.JOBS.pop, "_t_rot", None)
        shot = server.Handler._preview(h, "_t_rot", 1)
        self.assertTrue(shot.endswith("_r90.png"))
        import cv2
        im = cv2.imread(shot)
        self.assertIsNotNone(im)
        self.assertGreater(im.shape[1], im.shape[0])

        # 框选重识别：请求里必须带上 rot，服务端才能先转再裁
        called = {}
        old = server._ocr_call
        server._ocr_call = lambda req: called.update(req) or {"ok": True, "items": []}
        self.addCleanup(setattr, server, "_ocr_call", old)
        server.Handler._ocr_region(h, job, {"page": 1, "boxes": [[0, 0, 50, 20]]})
        self.assertEqual(called.get("rot"), 90)

        # 体检与能力边界：读 base.json 的 rots 跟着转，竖排误报不能挂在转过 90° 的页上
        self.assertEqual(server._rot_map(job), {"1": 90})
        q = page_quality.check_pdf(p, dpi=100, rots={"1": 90})
        self.assertEqual(q["pages"][0].get("rot"), 90)
        vp = _scan_pdf(os.path.join(d, "v.pdf"), _vert_text())
        kinds = [k for row in page_limits.analyze(vp)["pages"] for k in row["kinds"]]
        self.assertIn("vertical", kinds)
        kinds2 = [k for row in page_limits.analyze(vp, rots={"1": 90})["pages"]
                  for k in row["kinds"]]
        self.assertNotIn("vertical", kinds2)


class TestCrossPageTables(unittest.TestCase):
    """跨页续表：续页的表头/页码清掉，合计行与真数据一行不能少。

    判据借鉴 Snap2Excel-PP（pdf_merge.h），但每一条都按"宁可少合、不可错合"重写：
    清行只在已经判定要合并的两张表之间做，清错了就是丢数据。
    """

    H, W = 3500.0, 2480.0
    HDR = ["序号", "企业名称", "许可证号"]

    def _tbl(self, page, rows, y0, y1=3300.0):
        return P.Block(y0=y0, kind="table", rows=rows, page=page,
                       x0=100.0, x1=2300.0, y1=y1)

    def _merge(self, blocks):
        return P._merge_cross_page_tables(blocks, self.H, self.W)

    def test_noise_row_patterns(self):
        for row in (["第 2 页 共 3 页"], ["第2页"], ["共 3 页 第 2 页"], ["2/3"],
                    ["Page 2 of 3"], ["打印日期：2026-01-01"], ["验真码：AB12CD34"],
                    ["第 2 页", "", ""]):
            self.assertTrue(P._is_page_noise_row(row), row)
        # 合计行像页脚，但是真数据；普通数据行更不能误伤
        for row in (["合计", "100", ""], ["小计：50 元"], ["总计"], ["第 1 期", "甲"],
                    ["1", "甲", "X"], ["3", "乙", "Y"], ["", "", ""]):
            self.assertFalse(P._is_page_noise_row(row), row)

    def test_repeated_header_dropped_and_rows_appended(self):
        a = self._tbl(0, [self.HDR, ["1", "甲", "X"]], 100.0)
        b = self._tbl(1, [self.HDR, ["2", "乙", "Y"]], 200.0)
        out, n = self._merge([a, b])
        self.assertEqual(n, 1)
        self.assertEqual(len(out), 1)      # 续页那张表不能留在原位
        self.assertEqual(out[0].rows, [self.HDR, ["1", "甲", "X"], ["2", "乙", "Y"]])
        self.assertEqual(out[0].y1, 3300.0)

    def test_repeated_header_may_span_two_rows(self):
        """续页把表头重印两遍（或大标题+列名两行）：两行都是表头，要连跳到数据行。"""
        a = self._tbl(0, [self.HDR, ["1", "甲", "X"]], 100.0)
        b = self._tbl(1, [self.HDR, self.HDR, ["2", "乙", "Y"]], 200.0)
        out, n = self._merge([a, b])
        self.assertEqual(n, 1)
        self.assertEqual(out[0].rows, [self.HDR, ["1", "甲", "X"], ["2", "乙", "Y"]])

    def test_header_with_ocr_noise_still_matches_by_column(self):
        """表头错一个字（OCR 噪声）仍算重复表头：逐列比 LCS 容 1 字，不要求整串相等。"""
        noisy = ["序号", "企业名祢", "许可证号"]
        a = self._tbl(0, [self.HDR, ["1", "甲", "X"]], 100.0)
        b = self._tbl(1, [noisy, ["2", "乙", "Y"]], 200.0)
        out, n = self._merge([a, b])
        self.assertEqual(n, 1)
        self.assertEqual(out[0].rows[-1], ["2", "乙", "Y"])
        self.assertNotIn(noisy, out[0].rows)

    def test_page_noise_rows_around_and_inside_continuation(self):
        """续页首行的页码、尾行的打印信息都要清掉；真正的「合计」行必须留下。"""
        a = self._tbl(0, [self.HDR, ["1", "甲", "X"], ["第 1 页 共 2 页"]], 100.0)
        b = self._tbl(1, [["第 2 页 共 2 页"], self.HDR, ["2", "乙", "Y"],
                          ["合计", "2", ""], ["打印日期：2026-01-01"]], 200.0)
        out, n = self._merge([a, b])
        self.assertEqual(n, 1)
        self.assertEqual(out[0].rows,
                         [self.HDR, ["1", "甲", "X"], ["2", "乙", "Y"], ["合计", "2", ""]])

    def test_continuation_with_header_only_is_not_merged(self):
        """续页只有一行重复表头、没有数据：没有可并的东西，不能把那张表吞掉。"""
        a = self._tbl(0, [self.HDR, ["1", "甲", "X"]], 100.0)
        b = self._tbl(1, [self.HDR], 200.0)
        out, n = self._merge([a, b])
        self.assertEqual((n, len(out)), (0, 2))

    def test_unguarded_cases_do_not_merge(self):
        """老判据一条都不能松：页不相邻 / 不贴页底页顶 / 列数不同，都不合。"""
        a = self._tbl(0, [self.HDR, ["1", "甲", "X"]], 100.0)
        far = self._tbl(2, [self.HDR, ["2", "乙", "Y"]], 200.0)          # 隔了一页
        mid = self._tbl(1, [self.HDR, ["2", "乙", "Y"]], 2000.0)         # 不贴页顶
        wide = self._tbl(1, [["序号", "名称"], ["2", "乙"]], 200.0)       # 列数不同
        for blk in (far, mid, wide):
            out, n = self._merge([self._tbl(0, [self.HDR, ["1", "甲", "X"]], 100.0), blk])
            self.assertEqual((n, len(out)), (0, 2))


class TestImgToPdf(unittest.TestCase):
    def test_image_exif_orientation_is_applied(self):
        """手机竖拍的照片：像素横存 + EXIF=6，贴进 PDF 前必须摆正，否则页面朝向错一次。"""
        import fitz
        import img_to_pdf
        from PIL import Image
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        src = os.path.join(d, "photo.jpg")
        im = Image.new("RGB", (400, 200), (255, 255, 255))
        ex = Image.Exif()
        ex[0x0112] = 6
        im.save(src, exif=ex, format="JPEG")
        out = os.path.join(d, "o.pdf")
        self.assertEqual(img_to_pdf.build(out, [src]), 0)
        with fitz.open(out) as doc:
            r = doc[0].rect
        self.assertGreater(r.height, r.width)     # 摆正后是竖版

    def test_image_without_exif_is_untouched(self):
        import fitz
        import img_to_pdf
        from PIL import Image
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        src = os.path.join(d, "plain.png")
        Image.new("RGB", (400, 200), (255, 255, 255)).save(src)
        out = os.path.join(d, "o.pdf")
        self.assertEqual(img_to_pdf.build(out, [src]), 0)
        with fitz.open(out) as doc:
            r = doc[0].rect
        self.assertGreater(r.width, r.height)     # 没方向标记就按原样贴


if __name__ == "__main__":
    unittest.main(verbosity=2)
