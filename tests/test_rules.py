# -*- coding: utf-8 -*-
"""可复现的规则级回归（不跑 OCR，普通笔记本装好 requirements 即可执行）。

    python tests/test_rules.py
    python -m unittest discover -s tests -v

覆盖 1.3.0 的 4 个修复点、跨页断行两处边界、定稿版式、
结果级缓存签名与模型目录解析。每条断言都对应一次真实缺陷或声称功能。
"""
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "app"))

import docx
import numpy as np

import deco_filter
import docx_style
import md_out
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
