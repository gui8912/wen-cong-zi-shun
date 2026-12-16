# -*- coding: utf-8 -*-
"""
PDF → Word 本地工作台（HTTP 层纯标准库 · 全程本地）

为什么有这个：命令行跑一次会散落一堆中间文件（base.json / report.md / doubts.md / pages/*.png），
用户分不清哪个是交付件。改成"一个网页应用"：上传 → 看进度 → 看自检结果 → 下载 docx，
中间文件全部关进 work/<任务id>/ 里，界面上只暴露成稿与两份报告。

启动：
    python app/server.py [--port 9800] [--open]
    （解释器不在 PATH 时，用环境变量 PDF2WORD_PYTHON 指定）

不依赖 fastapi/flask；预览/版面叠加/成稿对照会用 pymupdf/python-docx，
因此服务台本身也要由装齐依赖的解释器启动（与转换脚本同一套环境）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SKILL_DIR = os.path.dirname(APP_DIR)
SCRIPTS = os.path.join(SKILL_DIR, "scripts")
WEB_DIR = os.path.join(APP_DIR, "web")
# PDF2WORD_WORK_DIR 可把任务目录挪走（多套任务分开、或跑隔离测试用），
# 默认仍是项目内 work/；清空任务只在这个目录的直接子目录里动手。
WORK_DIR = os.environ.get("PDF2WORD_WORK_DIR") or os.path.join(SKILL_DIR, "work")
UPLOAD_DIR = os.path.join(WORK_DIR, "_uploads")
RESULT_CACHE = os.path.join(WORK_DIR, "_resultcache")  # 内容寻址：同文件同参数跨任务复用

# 数字/编号校验是纯文本规则，直接 import scripts/ 下那一份——自检报告和工作台清单
# 必须同一个口径，否则报告说 3 处、界面说 5 处，人不知道该信哪个。
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)
import numcheck            # noqa: E402


def _file_sha256(path: str, limit: int = 64 << 20) -> str:
    """文件内容的 hash；大只读前 64MB（PDF 正文足够区分，避免大件每次重读全量）。"""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            left = limit
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                h.update(chunk)
                left -= len(chunk)
        st = os.stat(path)
        h.update(str(st.st_size).encode())
    except Exception:
        return ""
    return h.hexdigest()[:16]


def _cache_signature(opts: dict) -> str:
    """参数签名：任何影响转换结果的参数都必须进来，漏一个就会误用旧结果。"""
    keys = ("dpi", "table_mode", "table_pages", "borderless", "retry",
            "fast_ocr", "retry_low_score", "retry_dpi",
            "verify", "verify_pages", "figures", "figure_min_area", "format",
            "deskew", "xlsx")
    h = hashlib.sha256()
    for k in keys:
        h.update(f"{k}={opts.get(k)!r}|".encode("utf-8", "replace"))
    # 引擎/版式/判据任一脚本变了都必须失效：直接取 scripts 下全部 .py 的 mtime，
    # 免得新增模块（如 docx_style.py / para_rules.py）漏进来后旧成稿被反复复用。
    try:
        for name in sorted(n for n in os.listdir(SCRIPTS) if n.endswith(".py")):
            p = os.path.join(SCRIPTS, name)
            h.update(f"{name}@{int(os.path.getmtime(p))}|".encode())
    except Exception:
        pass
    # 模型来源换了也不能命中旧结果
    h.update(f"models={os.environ.get('PDF2WORD_MODELS_DIR', '')}"
             f"|{os.environ.get('PDF2WORD_MODELS_FALLBACK', '')}|".encode())
    return h.hexdigest()[:12]


def _engine_models_dir() -> str:
    """与 pdf_to_word.resolve_models_dir 同口径的模型目录；空表示由 RapidOCR 自动准备。"""
    files = ("PP-OCRv6_det_medium.onnx", "ch_ppocr_mobile_v2.0_cls_mobile.onnx",
             "PP-OCRv6_rec_medium.onnx", "ppocrv6_dict.txt")
    for c in (os.environ.get("PDF2WORD_MODELS_DIR", ""),
              os.path.join(SCRIPTS, "..", "models", "PP-OCRv6"),
              os.environ.get("PDF2WORD_MODELS_FALLBACK", "")):
        if c and all(os.path.isfile(os.path.join(c, f)) for f in files):
            return os.path.abspath(c)
    return ""


def _has_deps(exe: str) -> bool:
    """解释器是否装齐引擎依赖（渲染 + 成稿 + OCR 全链路），缺一样都不能选它。"""
    try:
        r = subprocess.run(
            [exe, "-c", "import fitz, docx, numpy, cv2, rapidocr, onnxruntime"],
            capture_output=True, timeout=25)
        return r.returncode == 0
    except Exception:
        return False


def _detect_python() -> str:
    """解释器探测顺序：环境变量 → 项目内 venv → 当前解释器 → 常见本机约定路径。"""
    env = os.environ.get("PDF2WORD_PYTHON")
    if env and os.path.isfile(env):
        return env
    root = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(root)
    for rel in ((".venv", "Scripts", "python.exe"), ("venv", "Scripts", "python.exe")):
        cand = os.path.join(root, *rel)
        if os.path.isfile(cand):
            return cand
    if sys.executable and _has_deps(sys.executable):
        return sys.executable
    # 可选的本机约定路径，由环境变量给出；不写死任何机器的绝对目录
    fallback = os.environ.get("PDF2WORD_PYTHON_FALLBACK", "")
    if fallback and os.path.isfile(fallback) and _has_deps(fallback):
        return fallback
    return sys.executable


PYTHON = _detect_python()
MAX_UPLOAD = 800 * 1024 * 1024
IS_WIN = os.name == "nt"

for _d in (WORK_DIR, UPLOAD_DIR):
    os.makedirs(_d, exist_ok=True)

JOBS: dict[str, "Job"] = {}
JOBS_LOCK = threading.Lock()

# 任务串行队列：OCR 单页就要吃满 CPU/内存，粘贴一批文件时并发跑 N 个进程
# 会把普通笔记本拖死（16 个任务同时起 16 个 onnxruntime 会话）。默认单 worker，
# 需要并行时用 PDF2WORD_WORKERS 显式调大。
JOB_QUEUE: "queue.Queue[Job]" = queue.Queue()
WORKERS = max(1, min(4, int(os.environ.get("PDF2WORD_WORKERS") or 1)))


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _py() -> str:
    if os.path.isfile(PYTHON):
        return PYTHON
    return sys.executable


def _child_env() -> dict:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


# 区域重识别用的常驻 OCR 进程：模型加载要两秒多，每点一次"重识别"都重载一遍
# 等于把最常见的操作做成最慢的操作。这里拉起来一直养着，请求走 stdin/stdout。
_OCR_PROC = None
_OCR_PLOCK = threading.Lock()
# 读 stdout 必须带超时：子进程一旦卡住（畸形裁图、模型异常），readline 会永久阻塞，
# 前端就永远停在"识别中…"，用户看到的就是"点了没反应"。
OCR_CALL_TIMEOUT = 120.0


def _ocr_call(req: dict, timeout: float | None = None) -> dict:
    """向常驻区域识别进程发一条请求，拿回一条 JSON。异常时杀掉进程下次重建。"""
    global _OCR_PROC
    timeout = OCR_CALL_TIMEOUT if timeout is None else float(timeout)
    with _OCR_PLOCK:
        try:
            if _OCR_PROC is None or _OCR_PROC.poll() is not None:
                _OCR_PROC = subprocess.Popen(
                    [_py(), os.path.join(SCRIPTS, "ocr_region.py"), "--serve"],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    text=True, encoding="utf-8", errors="replace", bufsize=1,
                    env=_child_env())
            proc = _OCR_PROC
            proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            box: queue.Queue = queue.Queue(maxsize=1)

            def _read() -> None:
                try:
                    box.put(proc.stdout.readline())
                except Exception as e:      # 管道被关掉
                    box.put(e)

            threading.Thread(target=_read, daemon=True).start()
            try:
                line = box.get(timeout=timeout)
            except queue.Empty:
                raise RuntimeError(f"识别进程 {max(1, int(timeout))} 秒没回音，已重启，请再点一次")
            if isinstance(line, Exception):
                raise line
            if not line:
                raise RuntimeError("识别进程已退出（可再试一次）")
            return json.loads(line)
        except Exception:
            try:
                if _OCR_PROC is not None:
                    _OCR_PROC.kill()
            except Exception:
                pass
            _OCR_PROC = None
            raise


def _safe_name(name: str) -> str:
    name = os.path.basename(name or "input.pdf")
    name = re.sub(r'[\\/:*?"<>|]+', "_", name).strip() or "input.pdf"
    return name if name.lower().endswith(".pdf") else name + ".pdf"


def _pdf_pages(path: str) -> int:
    """页数探测。

    服务台与转换脚本默认共用装齐依赖的解释器；若有人拿干净解释器直接起服务台，
    借转换解释器的 pymupdf 读一次，免得把任何上传都误判成"0 页的坏 PDF"。
    """
    try:
        import fitz  # type: ignore
    except ImportError:
        fitz = None
    if fitz is not None:
        try:
            with fitz.open(path) as doc:
                return doc.page_count
        except Exception:
            return 0
    try:
        r = subprocess.run(
            [_py(), "-c",
             "import fitz,sys;d=fitz.open(sys.argv[1]);n=d.page_count;d.close();print(n)",
             path], capture_output=True, timeout=30)
        if r.returncode == 0:
            # 有些版本 import fitz 会往 stdout 打弃用警告，只取最后一行数字
            tail = r.stdout.decode("utf-8", "replace").strip().splitlines()
            if tail:
                return int(tail[-1])
        return 0
    except Exception:
        return 0


IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif")


def _image_upload_path(uid: str) -> str:
    """按 upload_id 找回一张已上传的图片；id 形状不对就当没有。"""
    if not re.match(r"^[0-9a-f]{8}$", uid or ""):
        return ""
    for ext in IMG_EXTS:
        p = os.path.join(UPLOAD_DIR, uid + ext)
        if os.path.isfile(p):
            return p
    return ""


def _fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


# --------------------------------------------------------------------------- #
# 任务
# --------------------------------------------------------------------------- #
def _edits_count(path: str) -> int:
    """修订条数（段落改字 + 单元格改字 + 整表重排）。读不出来就当 0，不能让列表卡住。"""
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f) or {}
        return (len(d.get("paras") or {}) + len(d.get("cells") or {})
                + len(d.get("tables") or {}))
    except Exception:
        return 0


# 表格重排的护栏：OCR 出来的表不会超过这个量级，超了基本是前端 bug，
# 与其把成稿写成几百页，不如当场拒掉。
MAX_TROWS, MAX_TCOLS = 400, 60

ISSUE_THR = 0.90          # 与 audit.py 的 --min-score 默认值同口径


def _issue_key(kind: str, page, box, text: str) -> str:
    """一条疑点的稳定指纹：种类 + 页 + 框左上角 + 文字哈希。

    base.json 是 OCR 底稿，改字保存不会动它，所以同一处疑点每次算出来都是同一个键。
    人标的「已核」才能跨刷新、跨保存留下来——记不住进度，十几页的稿子核到第 8 条
    去喝口水，回来又得从第 1 条找，于是人干脆不核了。
    """
    b = box if isinstance(box, list) and len(box) >= 2 else [0, 0]
    try:
        pos = "%d,%d" % (round(float(b[0])), round(float(b[1])))
    except Exception:
        pos = "0,0"
    h = hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:8]
    try:
        pg = int(page or 0)
    except Exception:
        pg = 0
    return "%s:%d:%s:%s" % (kind, pg, pos, h)


def _issue_items(base: dict, thr: float = ISSUE_THR):
    """从底稿里摊出该人看一眼的行：低置信 + 被剔。

    只读、只算，不写盘——自检报告、疑点接口、批量标记三处都走这一个口径，
    免得界面上说「7 处」、报告里说「5 处」，人不知道该信哪个。
    """
    items, low, dropped = [], 0, 0
    for ln in base.get("lines") or []:
        txt = (ln.get("text") or "").strip()
        if not txt:
            continue
        try:
            page = int(ln.get("page") or 0)
        except Exception:
            page = 0
        try:
            score = round(float(ln.get("score") or 0.0), 4)
        except Exception:
            score = 0.0
        box = ln.get("box")
        if ln.get("dropped"):
            dropped += 1
            items.append({"kind": "dropped", "page": page, "text": txt, "score": score,
                          "box": box, "key": _issue_key("dropped", page, box, txt),
                          "why": "被判成页眉/页脚/装饰层，没进正文"})
        elif score < thr:
            low += 1
            items.append({"kind": "low", "page": page, "text": txt, "score": score,
                          "box": box, "key": _issue_key("low", page, box, txt),
                          "why": f"置信度 {score:.2f}，低于 {thr:.2f}"})
    # 先页后行位置：核对时顺着往下走，不用来回跳
    items.sort(key=lambda x: (x["page"], float((x.get("box") or [0, 0, 0, 1])[1] or 0)))
    return items, low, dropped


_LINE_KINDS = ("low", "dropped")


def _num_items(job):
    """数字与编号专项：金额大小写互校、全角数字、千分位错位、序号跳号/重号/体例。

    OCR 认错偏旁，人一眼就看出来；数字错一位（3 万变 30 万、第 3 条跳成第 5 条）
    字形上完全正常，只有逐位对着原件比才看得见——这类「看起来没问题」才是校对
    真正会漏的。所以单列一类，跟低置信行一起摆进同一张清单。

    读的是「原稿 + 已存改动」的合并态（blocks.json + edits.json），不是底稿：
    改对一处就该少报一处，拿底稿算的话，人改完刷新照旧指着那一行，等于告诉人
    「你改的没用」。老任务没有 blocks.json 时退回底稿段落，只能按原文找位置。
    """
    blocks, edits, raw = [], {}, None
    try:
        with open(job.blocks, encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        raw = None
    if isinstance(raw, list) and raw:
        try:
            with open(job.edits, encoding="utf-8") as f:
                edits = json.load(f) or {}
        except Exception:
            edits = {}
        ep = edits.get("paras") or {}
        ec = edits.get("cells") or {}
        et = edits.get("tables") or {}
        for i, b in enumerate(raw):
            page = b.get("page") or 1
            kind = b.get("kind")
            if kind in ("para", "heading"):
                blocks.append({"blk": i, "page": page, "where": "para",
                               "text": ep.get(str(i), b.get("text") or "")})
            elif kind == "table":
                grid = _clean_grid(et.get(str(i)))
                if grid:
                    rows = grid
                else:
                    rows = [[ec.get("%d:%d:%d" % (i, r, c), cell) if isinstance(cell, str) else ""
                             for c, cell in enumerate(row)]
                            for r, row in enumerate(b.get("rows") or [])]
                for r, row in enumerate(rows):
                    for c, cell in enumerate(row):
                        if (cell or "").strip():
                            # 单元格各自成块：金额表里两个数对不上，正是最该抓的
                            blocks.append({"blk": i, "page": page, "where": "cell",
                                           "cell": "%d:%d:%d" % (i, r, c), "text": cell})
    else:
        try:
            with open(job.base, encoding="utf-8") as f:
                paras = json.load(f).get("paragraphs") or []
        except Exception:
            paras = []
        for p in paras:
            if (p.get("text") or "").strip():
                blocks.append({"blk": -1, "page": p.get("page") or 1, "where": "para",
                               "text": p.get("text") or ""})
    items = numcheck.check_texts(blocks)
    for it in items:
        it["tag"] = numcheck.KIND_LABEL.get(it.get("kind"), it.get("kind"))
        # 块内疑点没有框坐标，用块下标占位：同一段同一句每次算出来的键都一样，
        # 「已核」才存得住；格子按 text 区分，同表不同格不会撞键。
        it["key"] = _issue_key(it["kind"], it["page"], [it.get("blk") if it.get("blk") is not None else 0, 0],
                               (it.get("hit") or "") + "\x00" + (it.get("text") or ""))
    return items


def _issue_order(it):
    """清单排序：先按页；同一页先认字（行位置），再数字与编号（块顺序）。

    行级疑点有框坐标，块级没有——拿一个占位序号糊在一起，等于每次刷新顺序都可能变，
    人核到一半回来找不到原来那条。
    """
    page = int(it.get("page") or 0)
    if it.get("kind") in _LINE_KINDS:
        try:
            y = float((it.get("box") or [0, 0, 0, 1])[1] or 0)
        except Exception:
            y = 0.0
        return (page, 0, y)
    return (page, 1, float(it.get("blk") if it.get("blk") is not None else 0))


# 折起来的两档页质：糊到底、干脆没字。都在"逐条改没用"这一列
_QUAL_FOLD = ("bad", "blank")


def _page_quality_map(job) -> dict:
    """读已有的体检结论，不重算。

    翻疑点清单时不该为了补一句"这页糊"再等一遍渲染——那要几十秒，
    人点开清单就是为了快。没有体检文件就返回空，清单照原样铺开。
    """
    path = getattr(job, "quality", None) or os.path.join(job.dir, "page_quality.json")
    try:
        with open(path, encoding="utf-8") as f:
            rows = (json.load(f) or {}).get("pages") or []
    except Exception:
        return {}
    out = {}
    for r in rows:
        try:
            out[int(r.get("page") or 0)] = r
        except (TypeError, ValueError):
            continue
    return out


def _issue_folds(items, qmap: dict):
    """把"页本身认不出"的那几页的疑点收成一行。

    这是疑点清单里最容易白做的一部分：第 3 页 120dpi，19 处低置信不是 19 个错，
    是同一件事的 19 种表现——人一条条核过去、一条条改，改完还是错的，而真正该做的
    只有一件：把那页重扫。所以这些条目默认折叠，一行说清"为什么折叠、怎么办"，
    要看再展开。

    只说"怎么摆"，不动"算多少"：胶囊上的待核数、已核数仍是全量，
    折叠只是别让 19 行噪音把该看的那 3 行挤出屏幕。全页都核过了就不折，
    那是人的核对记录，收起来等于把人做过的事藏了。
    """
    folds = []
    for lv in _QUAL_FOLD:
        pages, cnt, opn, why = [], 0, 0, ""
        for it in items:
            try:
                pg = int(it.get("page") or 0)
            except (TypeError, ValueError):
                continue
            q = qmap.get(pg)
            if not q or (q.get("level") or "") != lv:
                continue
            if pg not in pages:
                pages.append(pg)
                if not why:
                    why = ((q.get("reasons") or [""])[0] or "").strip()
            cnt += 1
            if not it.get("acked"):
                opn += 1
        if not pages or not opn:
            continue
        pages.sort()
        hint = ""
        for pg in pages:
            hint = ((qmap.get(pg) or {}).get("hints") or [""])[0] or ""
            if hint:
                break
        folds.append({"level": lv, "pages": pages, "count": cnt, "open": opn,
                      "why": why, "hint": hint})
    return folds


def _ack_path(job) -> str:
    return os.path.join(job.dir, "issues_ack.json")


def _load_ack(job) -> dict:
    """已核记录：{指纹: {"at": 时间戳}}。读不出来就当没核过，不能因此卡住清单。"""
    try:
        with open(_ack_path(job), encoding="utf-8") as f:
            d = json.load(f) or {}
        keys = d.get("keys")
        return keys if isinstance(keys, dict) else {}
    except Exception:
        return {}


def _save_ack(job, keys: dict) -> None:
    p = _ack_path(job)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"keys": keys, "updated": int(time.time())}, f,
                  ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def _clean_grid(g):
    """把前端给的表整体校验成矩形网格。返回 None 表示这张表不能用。

    增/删行会让行长度参差（原来 4 列，插一行空行只有 0 个格子），
    docx 那边是按 max(len(row)) 开表的，参差会印出缺格子的表，
    所以这里一律补空格补齐，宁可有空单元格也不能印歪。
    """
    if not isinstance(g, list) or not g:
        return None
    rows, width = [], 0
    for row in g:
        if not isinstance(row, list):
            return None
        cells = ["" if x is None else str(x) for x in row[:MAX_TCOLS]]
        width = max(width, len(cells))
        rows.append(cells)
        if len(rows) >= MAX_TROWS:
            break
    if not rows or width == 0:
        return None
    for row in rows:
        if len(row) < width:
            row.extend([""] * (width - len(row)))
    return rows


class Job:
    """一次转换 = 一个任务。所有中间产物锁在 work/<id>/ 下。"""

    def __init__(self, jid: str, filename: str, pdf_path: str, opts: dict):
        self.id = jid
        self.filename = filename
        self.pdf_path = pdf_path
        self.opts = opts
        self.dir = os.path.join(WORK_DIR, jid)
        os.makedirs(self.dir, exist_ok=True)
        self.docx = os.path.join(self.dir, "out.docx")
        self.md = os.path.join(self.dir, "out.md")
        self.base = os.path.join(self.dir, "base.json")
        # 人工修订相关：blocks 是"印刷源"，edits 只存差异，out.ocr.docx 是首次修订前的备份
        self.blocks = os.path.join(self.dir, "blocks.json")
        self.edits = os.path.join(self.dir, "edits.json")
        self.ocr_copy = os.path.join(self.dir, "out.ocr.docx")
        self.changelog = os.path.join(self.dir, "修订记录.md")
        self.xlsx = os.path.join(self.dir, "out.xlsx")
        self.report = os.path.join(self.dir, "自检报告.md")
        self.doubts = os.path.join(self.dir, "存疑清单.md")
        # 扫描质量体检：转换时顺手量一遍，之后随时读盘（不重算），见 page_quality.py
        self.quality = os.path.join(self.dir, "page_quality.json")
        # 能力边界：图里的字/竖排/算式这几类现在认不了，见 page_limits.py
        self.limits = os.path.join(self.dir, "page_limits.json")
        self.cond = threading.Condition()
        self.events: list[dict] = []
        self.logs: list[str] = []
        self.status = "queued"          # queued|running|done|error|canceled
        self.stage = "排队中"
        self.progress = 0.0
        self.pages = opts.get("pages_total") or 0
        self.cur_page = 0
        self.error = ""
        self.summary: dict = {}
        self.proc: subprocess.Popen | None = None
        self.t0 = time.time()
        self.elapsed = 0.0
        self.cancel_flag = False

    # -- 状态推送 -------------------------------------------------------- #
    def emit(self, kind: str, **data):
        ev = {"kind": kind, "t": round(time.time() - self.t0, 2), **data}
        with self.cond:
            self.events.append(ev)
            self.cond.notify_all()

    def log(self, line: str):
        line = line.rstrip()
        if not line:
            return
        with self.cond:
            self.logs.append(line)
            if len(self.logs) > 4000:
                del self.logs[:1000]
            self.cond.notify_all()
        self.emit("log", text=line)

    def set_stage(self, stage: str, progress: float | None = None):
        self.stage = stage
        if progress is not None:
            self.progress = max(0.0, min(100.0, progress))
        self.emit("stage", stage=stage, progress=self.progress)

    def snapshot(self, with_logs: bool = False) -> dict:
        d = {
            "id": self.id,
            "filename": self.filename,
            "status": self.status,
            "stage": self.stage,
            "progress": round(self.progress, 1),
            "pages": self.pages,
            "cur_page": self.cur_page,
            "elapsed": round((time.time() - self.t0) if self.status == "running" else self.elapsed, 1),
            "error": self.error,
            "opts": self.opts,
            "summary": self.summary,
            "has_docx": os.path.isfile(self.docx),
            "has_md": os.path.isfile(self.md),
            "has_xlsx": os.path.isfile(self.xlsx),
            "has_edits": os.path.isfile(self.edits),
            "has_changelog": os.path.isfile(self.changelog),
            "edits_count": _edits_count(self.edits),
            "format": (self.opts or {}).get("format") or "docx",
            "layout_from": (self.opts or {}).get("layout_from") or None,
            "layout": self.summary.get("layout") or None,
            "has_report": os.path.isfile(self.report),
            "has_doubts": os.path.isfile(self.doubts),
            "created": time.strftime("%Y-%m-%d %H:%M", time.localtime(self.t0)),
            "dir": self.dir,
            "size": _fmt_size(os.path.getsize(self.pdf_path)) if os.path.isfile(self.pdf_path) else "",
        }
        if with_logs:
            with self.cond:
                d["logs"] = list(self.logs[-200:])
        return d

    def save(self):
        try:
            with open(os.path.join(self.dir, "job.json"), "w", encoding="utf-8") as f:
                d = self.snapshot(with_logs=True)
                d["created_ts"] = self.t0
                json.dump(d, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    # -- 取消 ------------------------------------------------------------ #
    def cancel(self):
        self.cancel_flag = True
        p = self.proc
        if p and p.poll() is None:
            try:
                if IS_WIN:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)],
                                   capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
                else:
                    p.terminate()
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# 执行链
# --------------------------------------------------------------------------- #
def _run(job: Job, cmd: list[str], stage: str, p0: float, p1: float,
         page_span: tuple[int, int] | None = None, timeout: int = 7200) -> int:
    """跑一个子进程，实时把 stdout 转成进度与日志。"""
    job.set_stage(stage, p0)
    job.log(f"$ {' '.join(os.path.basename(c) if i == 1 else c for i, c in enumerate(cmd))}")
    kw = {}
    if IS_WIN:
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
        env=_child_env(), cwd=job.dir, **kw,
    )
    job.proc = proc
    started = time.time()
    assert proc.stdout is not None
    try:
        for raw in proc.stdout:
            if job.cancel_flag:
                break
            line = raw.rstrip()
            if not line:
                continue
            # tqdm 的进度条（\r 刷新）对界面无意义，且会把日志刷爆
            if "it/s]" in line or "BatchRec" in line:
                continue
            job.log(line)
            m = re.match(r"\[page (\d+)(?:/\d+)?\]", line)
            if m and page_span:
                total = max(1, job.pages or 1)
                frac = min(1.0, int(m.group(1)) / total)
                job.cur_page = int(m.group(1))
                job.set_stage(f"{stage} · 第 {job.cur_page}/{total} 页",
                              p0 + (p1 - p0) * frac * 0.96)
            if time.time() - started > timeout:
                job.log(f"ERROR: {stage} 超时 ({timeout}s)")
                proc.kill()
                break
    finally:
        rc = proc.wait()
        job.proc = None
    if not job.cancel_flag:
        job.set_stage(stage, p1)
    return rc


def _verify_pages(base_json: str, limit: int = 12) -> str:
    """挑出真正需要复核的页：低置信行 + 含表格的页。返回 '2,5,9' 或 ''（空=全量）。"""
    try:
        with open(base_json, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return ""
    score_hit: dict[int, int] = {}
    for ln in data.get("lines") or []:
        try:
            if not ln.get("dropped") and float(ln.get("score") or 1.0) < 0.93:
                score_hit[int(ln.get("page") or 0)] = score_hit.get(int(ln.get("page") or 0), 0) + 1
        except Exception:
            continue
    table_pages = {int(t.get("page") or 0) for t in (data.get("tables") or [])}
    ranked = [p for p, _ in sorted(score_hit.items(), key=lambda kv: -kv[1]) if p > 0]
    pages = list(dict.fromkeys(ranked + sorted(p for p in table_pages if p > 0)))[:limit]
    return ",".join(str(p) for p in pages)


def _rot_map(job) -> dict:
    """该任务的整页摆正表（base.json 的 rots：页号 -> 90/180/270）。

    体检和能力边界都在主流程之后独立渲染原页来量；转过 90° 的页如果不跟着转，
    "竖排行文""行高"这些量出来的都是躺着的字，结论会误报。读不到底稿就当没转过。
    """
    base = getattr(job, "base", "")
    if not base or not os.path.isfile(base):
        return {}
    try:
        with open(base, encoding="utf-8") as f:
            d = json.load(f)
        out = {}
        for k, v in (d.get("rots") or {}).items():
            rot = int(v) % 360
            if rot in (90, 180, 270):
                out[str(k)] = rot
        return out
    except Exception:
        return {}


def _quality_check(job, pages=None) -> dict:
    """扫描质量体检并落盘。pages 给定时只重算那几页，其余沿用旧结论。

    体检是"锦上添花"：模块缺失、渲染失败都只记一行日志，绝不挡住交付。
    但如果它自己把任务弄挂了，用户会以为是转换坏了——所以整段包在 try 里。
    """
    try:
        import page_quality
    except Exception as e:
        job.log(f"WARN: 体检模块不可用（{e}），跳过")
        return {}
    try:
        res = page_quality.check_pdf(job.pdf_path, dpi=200, pages=pages, rots=_rot_map(job))
    except Exception as e:
        job.log(f"WARN: 体检失败（{e}），跳过")
        return {}
    if not res:
        # 原件不在/0 页：空结论不能写盘，否则把上次的好体检覆盖成"没有可体检的页面"
        job.log("WARN: 体检没能进行（原 PDF 可能已移走），保留上次结论")
        return {}
    rows = res.get("pages") or []
    if pages:
        old = {}
        try:
            with open(job.quality, encoding="utf-8") as f:
                old = {int(r.get("page") or 0): r for r in (json.load(f).get("pages") or [])}
        except Exception:
            old = {}
        for r in rows:
            old[int(r.get("page") or 0)] = r
        rows = [old[k] for k in sorted(old) if k > 0]
        res = {"pages": rows, "summary": page_quality.summarize(rows)}
    try:
        with open(job.quality, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    except Exception as e:
        job.log(f"WARN: 体检结果写盘失败（{e}）")
    return res


def _quality_summary(path: str) -> dict:
    """只取整篇结论（列表页/任务卡要显示）；文件不在就当没体检过。"""
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("summary") or {}
    except Exception:
        return {}


def _limits_check(job) -> dict:
    """能力边界检查并落盘。和体检一样是"锦上添花"，失败只记日志、不挡交付。

    和体检分开跑：体检量原件（糊不糊），这里量"这套流程认不认得了"。
    合成一句话去提示"第 3 页那块图里的字没进来"——页质再好也补不上。
    """
    try:
        import page_limits
    except Exception as e:
        job.log(f"WARN: 能力边界模块不可用（{e}），跳过")
        return {}
    try:
        paras = page_limits.load_paragraphs(job.dir)
        res = page_limits.analyze(job.pdf_path, paragraphs=paras, rots=_rot_map(job))
    except Exception as e:
        job.log(f"WARN: 能力边界检查失败（{e}），跳过")
        return {}
    if not res:
        # 空结果不能当"查过没问题"写盘——那是给一张空白通行证
        job.log("WARN: 能力边界没能检查（原 PDF 可能已移走），跳过")
        return {}
    if not int((res.get("summary") or {}).get("checked") or 0):
        # 一页都没受检：total=0 长得跟"查完没发现"一样，但含义是"没查"，
        # 写进盘就等于替这份稿子背书
        job.log("WARN: 能力边界没查到任何页（原件可能已移走），跳过")
        return {}
    try:
        with open(job.limits, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    except Exception as e:
        job.log(f"WARN: 能力边界结果写盘失败（{e}）")
    return res


def _limits_summary(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("summary") or {}
    except Exception:
        return {}


# --------------------------------------------------------------------------- #
# 版式记忆：同批材料共用一套判定
# --------------------------------------------------------------------------- #
LAYOUTS: dict = {}       # jid -> {"fp":指纹, "opts":判定参数, "name":文件名, "at":时间}


def _layout_path(job) -> str:
    return os.path.join(job.dir, "layout.json")


def _save_job_layout(job) -> dict:
    """转换完把"这份长什么样 + 实际用了哪些判定"记下来，供同批文件匹配。"""
    try:
        import layout_profile
    except Exception:
        return {}
    try:
        fp = layout_profile.fingerprint(job.pdf_path)
    except Exception as e:
        job.log(f"WARN: 版式指纹没算出来（{e}）")
        return {}
    if not fp:
        return {}
    rec = {"fp": fp, "opts": {k: (job.opts or {}).get(k) for k in layout_profile.CARRY_KEYS},
           "name": job.filename, "at": time.strftime("%Y-%m-%d %H:%M"),
           "desc": layout_profile.describe(fp),
           "applied": (job.opts or {}).get("layout_from") or None}
    try:
        with open(_layout_path(job), "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)
        LAYOUTS[job.id] = rec
    except Exception as e:
        job.log(f"WARN: 版式记录写盘失败（{e}）")
    return rec


def _load_layouts():
    """启动时把历史任务的版式记录装进内存：匹配要在上传那一瞬间完成，不能现读盘。"""
    try:
        import layout_profile  # noqa: F401
    except Exception:
        return
    for jid in list(JOBS.keys()):
        p = os.path.join(WORK_DIR, jid, "layout.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            if rec.get("fp"):
                LAYOUTS[jid] = rec
        except Exception:
            continue


def _match_layout(fp: dict, exclude: str = "") -> dict:
    """找同批里最像的一份。返回 {id, score, name, desc, opts} 或 {}。"""
    if not fp or not LAYOUTS:
        return {}
    try:
        import layout_profile
    except Exception:
        return {}
    best, best_score = None, 0.0
    for jid, rec in LAYOUTS.items():
        if jid == exclude or not rec.get("fp"):
            continue
        # 只跟"完成了的任务"比：转换失败的 opts 是默认值，没有参考价值
        job = JOBS.get(jid)
        if job is not None and job.status != "done":
            continue
        try:
            sc = layout_profile.similarity(fp, rec["fp"])
        except Exception:
            continue
        if sc > best_score:
            best, best_score = jid, sc
    if not best or best_score < 0.86:
        return {}
    rec = LAYOUTS[best]
    carry = layout_profile.carry_opts(rec.get("fp") or {}, rec.get("opts") or {})
    # 无可沿用的判定就不报"同批"：没有实际作用，只会让人以为记忆生效了
    if not carry:
        return {}
    return {"id": best, "score": best_score, "name": rec.get("name") or best,
            "desc": rec.get("desc") or "", "opts": rec.get("opts") or {},
            "carry": carry, "at": rec.get("at") or ""}


# --------------------------------------------------------------------------- #
# 队列
# --------------------------------------------------------------------------- #
def submit(job: "Job"):
    """入队即算"已列入任务"：状态在列表里就是 queued，前端不必等线程起来。"""
    _ensure_workers()
    JOB_QUEUE.put(job)


def _worker_loop():
    while True:
        job = JOB_QUEUE.get()
        try:
            if job.cancel_flag:                 # 排队期间被取消，别再跑
                job.status, job.stage = "canceled", "已取消"
                job.emit("status", status="canceled")
                job.save()
                continue
            run_job(job)
        except Exception:
            traceback.print_exc()
        finally:
            JOB_QUEUE.task_done()


def _start_workers():
    for i in range(WORKERS):
        threading.Thread(target=_worker_loop, name=f"ocr-worker-{i}", daemon=True).start()


_WORKERS_LOCK = threading.Lock()
_WORKERS_STARTED = False


def _ensure_workers():
    """幂等启动：main() 会调一次，submit() 兜底（直接 import server 的脚本也能跑）。"""
    global _WORKERS_STARTED
    if _WORKERS_STARTED:
        return
    with _WORKERS_LOCK:
        if _WORKERS_STARTED:
            return
        _WORKERS_STARTED = True
        _start_workers()


def run_job(job: Job):
    o = job.opts
    fmt = (o.get("format") or "docx").lower()
    if fmt not in ("docx", "md"):
        fmt = "docx"
    out_path = job.md if fmt == "md" else job.docx
    try:
        job.status = "running"
        job.set_stage("准备中", job.progress)
        job.save()
        job.emit("status", status="running")

        # ---- 0. 内容寻址缓存：同文件+同参数跨任务复用 ---------------- #
        # 以 sha256(文件内容) + 参数签名建键；文件名不参与，改名也命中。
        # 命中后整段转换/自检/复核的产物直接拷回本任务目录，不动引擎。
        fh = _file_sha256(job.pdf_path)
        sig = _cache_signature(o)
        ck = f"{fh}-{sig}"
        cdir = os.path.join(RESULT_CACHE, ck)
        cache_files = ("out.docx", "out.md", "base.json", "自检报告.md", "out.xlsx",
                       "blocks.json", "audit_summary.json", "存疑清单.md", "verify_summary.json",
                       "page_quality.json", "page_limits.json")
        # 核心件：交付件 + 底稿。md 任务的 docx 是自检载体，也必须齐。
        core = ("out.md", "out.docx", "base.json") if fmt == "md" else ("out.docx", "base.json")
        hit = bool(fh) and all(os.path.isfile(os.path.join(cdir, n)) for n in core)
        if hit:
            job.log(f"缓存命中 {ck[:12]}…：同内容同参数，直接复用成稿")
            os.makedirs(cdir, exist_ok=True)
            for n in cache_files:
                src = os.path.join(cdir, n)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(job.dir, n))
            job.summary["cache"] = {"hit": True, "key": ck[:16]}
            job.summary["quality"] = _quality_summary(job.quality) if os.path.isfile(job.quality) else {}
            job.summary["limits"] = _limits_summary(job.limits) if os.path.isfile(job.limits) else {}
            job.set_stage("完成（缓存命中）", 100.0)
            job.progress = 100.0
            job.status = "done"
            job.elapsed = round(time.time() - job.t0, 1)
            job.emit("status", status="done", elapsed=job.elapsed, cached=True)
            job.log(f"DONE 缓存命中 用时 {job.elapsed}s")
            job.save()
            return

        # ---- 1. 转换（强制 OCR） ------------------------------------- #
        cmd = [_py(), os.path.join(SCRIPTS, "pdf_to_word.py"), job.pdf_path,
               "-o", out_path, "--audit-json", job.base,
               "--format", fmt,
               "--dpi", str(int(o.get("dpi") or 300)),
               "--table-mode", o.get("table_mode") or "auto",
               "--cache-dir", os.path.join(job.dir, "cache"),
               "--blocks-json", job.blocks]
        if o.get("xlsx", True):
            # 有表格才有文件；没表格时引擎只打一行日志，不算失败
            cmd += ["--xlsx", job.xlsx]
        if o.get("deskew", "auto") != "auto":
            cmd += ["--deskew", str(o.get("deskew"))]
        if fmt == "md":
            # md 任务同时留一份 docx：自检脚本按 docx 结构逐块比对，
            # 同一遍 OCR 出两个文件，不为审计再跑一次识别。
            cmd += ["--also-docx", job.docx]
        if o.get("retry", True):
            cmd += ["--retry-low-score", "0.90", "--retry-dpi", "400"]
        else:
            cmd += ["--retry-low-score", "0"]
        if o.get("table_pages"):
            cmd += ["--table-pages", o["table_pages"]]
        if not o.get("borderless", True):
            cmd += ["--no-borderless"]
        if o.get("fast_ocr"):
            cmd += ["--fast-ocr"]
        t1 = time.time()
        rc = _run(job, cmd, "识别与还原", 2, 66, page_span=(0, 0))
        job.elapsed_convert = round(time.time() - t1, 1)
        if job.cancel_flag:
            job.status, job.stage = "canceled", "已取消"
            job.emit("status", status="canceled")
            job.save()
            return
        if rc != 0 or not os.path.isfile(out_path):
            raise RuntimeError(f"转换失败（退出码 {rc}），详见运行日志")

        # ---- 1.5 扫描质量体检 ---------------------------------------- #
        # 放在自检之前：自检读的是成稿，而体检读原 PDF，两者不冲突；先出结论，
        # 后面的疑点才有"是模型不行还是原件不行"的参照。
        job.set_stage("扫描质量体检", 66)
        q = _quality_check(job)
        if q:
            job.summary["quality"] = q.get("summary") or {}
            job.emit("quality", data=job.summary["quality"])
            job.log("体检：" + (q["summary"].get("advice") or ""))

        # ---- 1.6 能力边界：这块认不认得了 ----------------------------- #
        # 紧跟着体检放，因为两者一读原件一读"原件+已识别文本"：体检说"这页糊"，
        # 这里补一句"就算糊修好了，那块图里的字也进不来"。页质正常但这里有内容时，
        # 界面要能单独说出来——不然"体检正常"会被当成"内容齐了"。
        job.set_stage("能力边界", 70)
        lim = _limits_check(job)
        if lim:
            job.summary["limits"] = lim.get("summary") or {}
            job.emit("limits", data=job.summary["limits"])
            if (job.summary["limits"] or {}).get("total"):
                job.log("能力边界：" + (job.summary["limits"].get("advice") or ""))

        # ---- 2. 交付前自检 ------------------------------------------- #
        sum_audit = os.path.join(job.dir, "audit_summary.json")
        rc2 = _run(job, [_py(), os.path.join(SCRIPTS, "audit.py"), job.docx,
                         "--audit-json", job.base, "--report", job.report,
                         "--summary-json", sum_audit], "交付前自检", 66, 80)
        audit_data = {}
        if os.path.isfile(sum_audit):
            try:
                audit_data = json.load(open(sum_audit, encoding="utf-8"))
            except Exception:
                audit_data = {}
            job.summary["audit"] = audit_data
            job.emit("audit", data=audit_data)
        if rc2 not in (0, 1):
            job.log(f"WARN: 自检异常退出（码 {rc2}），但成稿已生成")

        # ---- 3. 逐行复核（默认只挑疑难页） --------------------------- #
        mode = o.get("verify") or "auto"
        pages = ""
        if mode != "off":
            pages = o.get("verify_pages") or (_verify_pages(job.base) if mode == "auto" else "")
            sum_ver = os.path.join(job.dir, "verify_summary.json")
            cmd = [_py(), os.path.join(SCRIPTS, "verify_lines.py"), job.pdf_path,
                   "--audit-json", job.base, "-o", job.doubts,
                   "--summary-json", sum_ver, "--dpi", str(int(o.get("dpi") or 300))]
            if pages:
                cmd += ["--pages", pages]
            job.set_stage("逐行复核" + (f" · 第 {pages} 页" if pages else " · 全量"), 80)
            rc3 = _run(job, cmd, "逐行复核" + (f" · 第 {pages} 页" if pages else " · 全量"), 80, 96)
            if os.path.isfile(sum_ver):
                try:
                    vad = json.load(open(sum_ver, encoding="utf-8"))
                    job.summary["verify"] = {"pages": pages, "doubts": len(vad.get("doubts") or []),
                                             "ok": vad.get("ok")}
                    job.emit("verify", data=job.summary["verify"])
                except Exception:
                    pass
            if rc3 not in (0, 1):
                job.log("WARN: 复核异常退出，存疑清单可能不完整")

        # ---- 4. 写缓存 + 收尾 --------------------------------------- #
        if fh and sig:
            try:
                os.makedirs(cdir, exist_ok=True)
                for n in cache_files:
                    src = os.path.join(job.dir, n)
                    if os.path.isfile(src):
                        shutil.copy2(src, os.path.join(cdir, n))
                job.log(f"缓存写入 {ck[:12]}…（下次同内容同参数秒出）")
            except Exception as e:
                job.log(f"WARN: 缓存写入失败（不影响交付）: {e}")
        job.summary["cache"] = {"hit": False, "key": ck[:16]}
        lay = _save_job_layout(job)
        if lay:
            job.summary["layout"] = {"desc": lay.get("desc"), "source": lay.get("applied")}
        job.progress = 100.0
        job.status = "done"
        job.elapsed = round(time.time() - job.t0, 1)
        job.set_stage("完成", 100.0)
        job.emit("status", status="done", elapsed=job.elapsed)
        job.log(f"DONE 用时 {job.elapsed}s")
        job.save()
    except Exception as e:
        job.status, job.error = "error", str(e)
        job.stage = "出错"
        job.elapsed = round(time.time() - job.t0, 1)
        job.log("ERROR: " + str(e))
        job.log(traceback.format_exc(limit=3))
        job.emit("status", status="error", error=str(e))
        job.save()


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
def _read_json(handler) -> dict:
    n = int(handler.headers.get("Content-Length") or 0)
    if n <= 0:
        return {}
    return json.loads(handler.rfile.read(n).decode("utf-8") or "{}")


class Handler(BaseHTTPRequestHandler):
    server_version = "PDF2Word/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):  # 静音访问日志，只在出错时喊
        if str(a[1] if len(a) > 1 else "") not in ("200", "204", "304"):
            sys.stderr.write("[http] %s\n" % (fmt % a))

    # -- 响应助手 ---------------------------------------------------- #
    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _err(self, msg, code=400):
        self._json({"ok": False, "error": msg}, code)

    def _file(self, path, download_name="", no_cache=False):
        if not os.path.isfile(path):
            self._err("文件不存在", 404)
            return
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        size = os.path.getsize(path)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(size))
        if no_cache:
            # 单文件前端：浏览器按启发式缓存了 index.html，改完按钮人刷新还是旧的，
            # 报上来就成了"你说的那个链接我这儿没有"。宁可不缓存，它只有一个文件。
            self.send_header("Cache-Control", "no-store, must-revalidate")
        if download_name:
            from urllib.parse import quote
            self.send_header("Content-Disposition",
                             f"attachment; filename*=UTF-8''{quote(download_name)}")
        self.end_headers()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(1 << 16)
                if not chunk:
                    break
                self.wfile.write(chunk)

    # -- GET --------------------------------------------------------- #
    def do_GET(self):
        u = urlparse(self.path)
        path, qs = unquote(u.path), parse_qs(u.query)
        try:
            if path in ("/", "/index.html"):
                return self._file(os.path.join(WEB_DIR, "index.html"), no_cache=True)
            if path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if path.startswith("/web/"):
                rel = path[5:]
                full = os.path.normpath(os.path.join(WEB_DIR, rel))
                if not full.startswith(WEB_DIR):
                    return self._err("非法路径", 403)
                return self._file(full)
            if path == "/api/health":
                return self._json({
                    "ok": True, "python": _py(),
                    # 没有显式权重目录时由 RapidOCR 自动准备 PPOCRV6 medium，
                    # 不能因为不是作者本机的 D:\OCR 就报"模型缺失"。
                    "engine": bool(_engine_models_dir()) or _has_deps(_py()),
                    "models": _engine_models_dir() or "rapidocr-auto",
                    "workdir": WORK_DIR, "jobs": len(JOBS),
                })
            if path == "/api/jobs":
                with JOBS_LOCK:
                    items = [j.snapshot() for j in sorted(JOBS.values(), key=lambda x: -x.t0)]
                return self._json({"ok": True, "jobs": items})
            m = re.match(r"^/api/jobs/([0-9a-f]{8})$", path)
            if m:
                job = JOBS.get(m.group(1))
                if not job:
                    return self._err("任务不存在", 404)
                return self._json({"ok": True, "job": job.snapshot(with_logs=True),
                                   "events": len(job.events)})
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/events$", path)
            if m:
                cur = qs.get("from", [self.headers.get("Last-Event-ID") or "0"])[0]
                return self._sse(JOBS.get(m.group(1)), int(cur or 0))
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/(docx|md|xlsx|report|doubts|changelog|log)$", path)
            if m:
                job = JOBS.get(m.group(1))
                if not job:
                    return self._err("任务不存在", 404)
                kind = m.group(2)
                stem = os.path.splitext(job.filename)[0]
                if kind == "docx":
                    return self._file(job.docx, stem + ".docx")
                if kind == "md":
                    return self._file(job.md, stem + ".md")
                if kind == "xlsx":
                    return self._file(job.xlsx, stem + "_表格.xlsx")
                if kind == "report":
                    return self._file(job.report, stem + "_自检报告.md")
                if kind == "doubts":
                    return self._file(job.doubts, stem + "_存疑清单.md")
                if kind == "changelog":
                    return self._file(job.changelog, stem + "_修订记录.md")
                return self._json({"ok": True, "logs": job.logs[-2000:]})
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/page/(\d+)$", path)
            if m:
                return self._preview(m.group(1), int(m.group(2)))
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/layout/(\d+)$", path)
            if m:
                return self._layout(JOBS.get(m.group(1)), int(m.group(2)))
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/docx-blocks$", path)
            if m:
                return self._docx_blocks(JOBS.get(m.group(1)))
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/editable$", path)
            if m:
                return self._editable(JOBS.get(m.group(1)))
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/issues$", path)
            if m:
                return self._issues(JOBS.get(m.group(1)))
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/quality$", path)
            if m:
                return self._quality(JOBS.get(m.group(1)), qs)
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/limits$", path)
            if m:
                return self._limits(JOBS.get(m.group(1)), qs)
            return self._err("未找到", 404)
        except BrokenPipeError:
            return
        except Exception as e:
            traceback.print_exc()
            return self._err(f"服务端错误: {e}", 500)

    # -- POST -------------------------------------------------------- #
    # -- DELETE ------------------------------------------------------- #
    def do_DELETE(self):
        u = urlparse(self.path)
        path = unquote(u.path)
        try:
            if path != "/api/jobs":
                return self._err("未找到", 404)
            return self._json(clear_jobs())
        except Exception as e:
            traceback.print_exc()
            return self._err(f"清空失败: {e}", 500)

    def do_POST(self):
        u = urlparse(self.path)
        path, qs = unquote(u.path), parse_qs(u.query)
        try:
            if path == "/api/upload":
                return self._upload(qs)
            if path == "/api/upload-image":
                return self._upload_image(qs)
            if path == "/api/jobs":
                body = _read_json(self)
                img_ids = [str(x) for x in (body.get("upload_ids") or [])]
                upload_id = body.get("upload_id") or ""
                jid = uuid.uuid4().hex[:8]
                jdir = os.path.join(WORK_DIR, jid)
                os.makedirs(jdir, exist_ok=True)
                opts = dict(body.get("opts") or {})
                # 同批沿用：前端已把匹配到的判定填进表单，这里只补它没带的键，
                # 并记下来源——界面上要写明"这份是跟着上一份判的"，判错才知道改哪。
                lay = body.get("layout_from") or {}
                ljid = str(lay.get("id") or "")
                if ljid and ljid in LAYOUTS:
                    try:
                        import layout_profile
                        rec = LAYOUTS[ljid]
                        for k, v in layout_profile.carry_opts(rec.get("fp") or {},
                                                              rec.get("opts") or {}).items():
                            opts.setdefault(k, v)
                        opts["layout_from"] = {"id": ljid, "score": lay.get("score") or 0,
                                               "name": rec.get("name") or ljid}
                    except Exception:
                        pass
                if img_ids:
                    # 粘贴的一组截图 = 同一份材料的分页，合成一个 PDF 一个任务
                    imgs = [_image_upload_path(u) for u in img_ids]
                    if not imgs or any(not p for p in imgs):
                        return self._err("截图已失效，请重新粘贴", 400)
                    name = _safe_name(body.get("filename")
                                      or f"粘贴截图_{time.strftime('%m%d_%H%M')}.pdf")
                    dst = os.path.join(jdir, name)
                    r = subprocess.run(
                        [_py(), os.path.join(SCRIPTS, "img_to_pdf.py"), dst] + imgs,
                        capture_output=True, text=True, encoding="utf-8",
                        errors="replace", timeout=600, env=_child_env())
                    for p in imgs:
                        try:
                            os.remove(p)
                        except Exception:
                            pass
                    if r.returncode != 0 or not os.path.isfile(dst):
                        return self._err("截图合成 PDF 失败：" +
                                         ((r.stdout or "") + (r.stderr or "")).strip()[-300:], 500)
                else:
                    src = os.path.join(UPLOAD_DIR, f"{upload_id}.pdf")
                    if not re.match(r"^[0-9a-f]{8}$", upload_id) or not os.path.isfile(src):
                        return self._err("上传文件已失效，请重新上传", 400)
                    name = _safe_name(body.get("filename") or "input.pdf")
                    dst = os.path.join(jdir, name)
                    os.replace(src, dst)
                opts["pages_total"] = _pdf_pages(dst)
                job = Job(jid, name, dst, opts)
                with JOBS_LOCK:
                    JOBS[jid] = job
                job.save()
                submit(job)
                return self._json({"ok": True, "job": job.snapshot()})
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/ocr-region$", path)
            if m:
                job = JOBS.get(m.group(1))
                if not job:
                    return self._err("任务不存在", 404)
                return self._ocr_region(job, _read_json(self))
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/issues/ack$", path)
            if m:
                job = JOBS.get(m.group(1))
                if not job:
                    return self._err("任务不存在", 404)
                return self._ack_issues(job, _read_json(self))
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/edits$", path)
            if m:
                job = JOBS.get(m.group(1))
                if not job:
                    return self._err("任务不存在", 404)
                return self._save_edits(job, _read_json(self))
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/edits/reset$", path)
            if m:
                job = JOBS.get(m.group(1))
                if not job:
                    return self._err("任务不存在", 404)
                if job.status in ("running", "queued"):
                    return self._err("任务正在转换，等完成后再操作", 409)
                err = self._reset_edits(job)
                if err:
                    return self._err(err, 400)
                return self._json({"ok": True, "job": job.snapshot(), "count": 0})
            m = re.match(r"^/api/jobs/([0-9a-f]{8})/(cancel|open|retry)$", path)
            if m:
                job = JOBS.get(m.group(1))
                if not job:
                    return self._err("任务不存在", 404)
                act = m.group(2)
                if act == "cancel":
                    job.cancel()
                    return self._json({"ok": True})
                if act == "open":
                    target = job.md if ((job.opts or {}).get("format") == "md"
                                        and os.path.isfile(job.md)) else job.docx
                    if not os.path.isfile(target):
                        target = job.dir
                    if IS_WIN:
                        subprocess.Popen(["explorer", "/select," + target]
                                         if os.path.isfile(target) else ["explorer", target])
                    return self._json({"ok": True})
                if act == "retry":
                    body = _read_json(self)
                    opts = dict(body.get("opts") or job.opts)
                    opts["pages_total"] = job.pages
                    jid = uuid.uuid4().hex[:8]
                    jdir = os.path.join(WORK_DIR, jid)
                    os.makedirs(jdir, exist_ok=True)
                    dst = os.path.join(jdir, job.filename)
                    import shutil
                    shutil.copy2(job.pdf_path, dst)
                    # 带上上一轮的页级缓存：改参数重跑时能命中的页直接复用（断点续跑）
                    src_cache = os.path.join(job.dir, "cache")
                    if os.path.isdir(src_cache):
                        try:
                            shutil.copytree(src_cache, os.path.join(jdir, "cache"))
                        except Exception:
                            pass
                    nj = Job(jid, job.filename, dst, opts)
                    with JOBS_LOCK:
                        JOBS[jid] = nj
                    nj.save()
                    submit(nj)
                    return self._json({"ok": True, "job": nj.snapshot()})
            return self._err("未找到", 404)
        except BrokenPipeError:
            return
        except Exception as e:
            traceback.print_exc()
            return self._err(f"服务端错误: {e}", 500)

    # -- 图片上传（Ctrl+V 粘贴截图） ---------------------------------- #
    _IMG_MAGIC = (
        (b"\x89PNG\r\n\x1a\n", ".png"),
        (b"\xff\xd8\xff", ".jpg"),
        (b"BM", ".bmp"),
        (b"GIF87a", ".gif"), (b"GIF89a", ".gif"),
        (b"RIFF", ".webp"),          # 再看第 8-12 字节是否 WEBP
    )

    def _upload_image(self, qs):
        total = int(self.headers.get("Content-Length") or 0)
        if total <= 0:
            return self._err("空图片", 400)
        if total > 60 * 1024 * 1024:
            return self._err("单张图片过大（上限 60MB）", 413)
        raw = self.rfile.read(total)
        if len(raw) != total:
            return self._err("上传中断", 400)
        # 按文件头定扩展名：浏览器给的 name 只作展示，不能决定落盘类型
        ext = ""
        for magic, e in self._IMG_MAGIC:
            if raw.startswith(magic):
                ext = e
                break
        if ext == ".webp" and raw[8:12] != b"WEBP":
            ext = ""
        if not ext:
            return self._err("不是可识别的图片（支持 PNG/JPG/BMP/GIF/WEBP）", 400)
        uid = uuid.uuid4().hex[:8]
        with open(os.path.join(UPLOAD_DIR, uid + ext), "wb") as f:
            f.write(raw)
        name = os.path.basename(qs.get("name", ["paste" + ext])[0]) or ("paste" + ext)
        self._json({"ok": True, "upload_id": uid, "filename": name,
                    "size": _fmt_size(total)})

    # -- 上传 -------------------------------------------------------- #
    def _upload(self, qs):
        total = int(self.headers.get("Content-Length") or 0)
        if total <= 0:
            return self._err("空文件", 400)
        if total > MAX_UPLOAD:
            return self._err(f"文件过大（上限 {MAX_UPLOAD // 1024 // 1024}MB）", 413)
        name = _safe_name(qs.get("name", ["input.pdf"])[0])
        uid = uuid.uuid4().hex[:8]
        tmp = os.path.join(UPLOAD_DIR, f"{uid}.pdf")
        left = total
        with open(tmp, "wb") as f:
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        if left > 0:
            os.remove(tmp)
            return self._err("上传中断", 400)
        pages = _pdf_pages(tmp)
        if pages == 0:
            os.remove(tmp)
            return self._err("不是可解析的 PDF（或已加密、或 pymupdf 未装齐）", 400)
        # 上传这一瞬间就把"同批"认出来：等用户点开始转换时再算，提示就来不及了
        match = {}
        try:
            import layout_profile
            fp = layout_profile.fingerprint(tmp)
            match = _match_layout(fp)
            if match:
                match["fp"] = fp
        except Exception:
            match = {}
        self._json({"ok": True, "upload_id": uid, "filename": name,
                    "pages": pages, "size": _fmt_size(total),
                    "layout_match": match})

    # -- SSE --------------------------------------------------------- #
    def _sse(self, job, cursor):
        if not job:
            return self._err("任务不存在", 404)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.wfile.write(b": connected\n\n")
        self.wfile.flush()
        last_ping = time.time()
        try:
            while True:
                with job.cond:
                    while cursor >= len(job.events) and job.status in ("queued", "running"):
                        job.cond.wait(10)
                        break
                    batch = job.events[cursor:]
                for ev in batch:
                    payload = json.dumps(ev, ensure_ascii=False)
                    self.wfile.write(f"id: {cursor}\ndata: {payload}\n\n".encode("utf-8"))
                    cursor += 1
                if batch:
                    self.wfile.flush()
                    last_ping = time.time()
                else:
                    if job.status not in ("queued", "running"):
                        break
                    if time.time() - last_ping > 12:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                        last_ping = time.time()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    # -- 预览 -------------------------------------------------------- #
    def _skew_of(self, job, page) -> float:
        """该页 OCR 时用的纠偏角（度）。预览必须按同角度摆正，叠加层才对得上。"""
        base = getattr(job, "_base_cache", None)
        if base is None:
            try:
                with open(job.base, encoding="utf-8") as f:
                    base = json.load(f)
            except Exception:
                return 0.0
            job._base_cache = base
        try:
            return float((base.get("skews") or {}).get(str(page)) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    def _rot_of(self, job, page) -> int:
        """该页 OCR 时的整页摆正角（90/180/270，顺时针）。预览/叠加层/框选都要同序合成。"""
        base = getattr(job, "_base_cache", None)
        if base is None:
            try:
                with open(job.base, encoding="utf-8") as f:
                    base = json.load(f)
            except Exception:
                return 0
            job._base_cache = base
        try:
            rot = int((base.get("rots") or {}).get(str(page)) or 0) % 360
        except (TypeError, ValueError):
            return 0
        return rot if rot in (90, 180, 270) else 0

    def _drop_boxes_of(self, job, page) -> list:
        """底稿里被判成页眉/页脚的行框（canonical）。

        整页框重识别时用这批框剔行：底稿已经判过一遍，重来不该判出第二套结论
        （实测页眉"需要考虑两个方面"会被并进第一段）。用户只框页眉那一小块时
        不会用到它——那是特意圈进来的，得留着。
        """
        base = getattr(job, "_base_cache", None)
        if base is None:
            try:
                with open(job.base, encoding="utf-8") as f:
                    base = json.load(f)
            except Exception:
                return []
            job._base_cache = base
        out = []
        for ln in (base.get("lines") or []):
            if not ln.get("dropped") or not ln.get("box"):
                continue
            try:
                if int(ln.get("page") or 0) != int(page):
                    continue
                out.append([float(v) for v in ln["box"]])
            except (TypeError, ValueError):
                continue
        return out

    def _preview(self, jid, page):
        job = JOBS.get(jid)
        if not job:
            return self._err("任务不存在", 404)
        # 左栏是对照用的主视图，要经得起放大看小字：132dpi（A4 约 1090×1540）。
        # 缓存名带 dpi 与整页摆正角：改清晰度、或转换完成后才知道该页要转 90°，
        # 都不会拿到旧图（转换进行中请求过预览时，rot 还是 0）。
        dpi = 132
        rot = self._rot_of(job, page)
        ang = self._skew_of(job, page)
        suffix = f"_r{rot}" if rot else ""
        cache = os.path.join(job.dir, "pages", f"p{page:03d}@{dpi}{suffix}.png")
        if not os.path.isfile(cache):
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            try:
                import fitz  # type: ignore
                with fitz.open(job.pdf_path) as doc:
                    if page < 1 or page > doc.page_count:
                        return self._err("页码越界", 404)
                    pix = doc[page - 1].get_pixmap(dpi=dpi)
                    if not ((rot or ang) and self._save_rotated(pix, cache, ang, rot)):
                        pix.save(cache)
            except Exception as e:
                return self._err(f"渲染失败: {e}", 500)
        return self._file(cache)

    @staticmethod
    def _save_rotated(pix, out_png, angle: float, rot: int = 0) -> bool:
        """按 rot（顺时针 90/180/270）再 angle（微斜）把 pixmap 摆正后存盘；
        依赖缺失则返回 False 走原图。顺序必须与 OCR 时一致：先整页转、再微调。"""
        try:
            import numpy as np
            import cv2
        except Exception:
            return False
        try:
            import deskew
            import orient
            n = pix.n
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, n)
            if n == 1:
                arr = np.repeat(arr, 3, axis=2)
            elif n == 4:
                arr = arr[:, :, :3]
            if rot:
                arr = orient.rotate_quarter(arr, rot)
            if angle:
                arr = deskew.rotate_keep_size(arr, angle)
            cv2.imwrite(out_png, cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR))
            return True
        except Exception:
            return False

    # -- 版面叠加（P1-2）：把底稿的行/表坐标喂给前端画 SVG ------------ #
    def _quality(self, job, qs):
        """扫描质量体检结果。默认读转换时算好的那份；refresh=1 重算。

        ?page=3 只重算那一页并并回整篇——用户对着某页看着不对劲时，单页重算
        比整篇重来快得多，也不会把别的页结论冲掉。
        """
        if not job:
            return self._err("任务不存在", 404)
        refresh = (qs.get("refresh") or ["0"])[0] not in ("", "0", "false", "no")
        one = (qs.get("page") or [""])[0]
        try:
            pages = [int(one)] if one else None
        except ValueError:
            return self._err("page 必须是数字", 400)
        data = None
        if not refresh and os.path.isfile(job.quality):
            try:
                with open(job.quality, encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = None
        if data is None or refresh:
            data = _quality_check(job, pages=pages)
            job.summary["quality"] = (data or {}).get("summary") or {}
            if data:
                try:
                    job.save()
                except Exception:
                    pass
        if not data:
            return self._err("体检没能完成（原 PDF 可能已移走）", 409)
        return self._json({"ok": True, **data})

    def _limits(self, job, qs):
        """这块认不认得了：读已有结论，refresh=1 才重算。

        重算要渲染，几十页要几秒；点开看一眼的人等不起，所以默认只读盘。
        """
        if not job:
            return self._err("任务不存在", 404)
        refresh = (qs.get("refresh") or ["0"])[0] not in ("", "0", "false", "no")
        data = None
        if not refresh and os.path.isfile(job.limits):
            try:
                with open(job.limits, encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = None
        if data is None:
            data = _limits_check(job)
            if data:
                # 只在真查到了才回写摘要：空结果写回去，会把上次查到的结论抹成"没问题"
                job.summary["limits"] = data.get("summary") or {}
                try:
                    job.save()
                except Exception:
                    pass
        if not data:
            return self._err("能力边界没能检查（原 PDF 可能已移走）", 409)
        return self._json({"ok": True, **data})

    def _layout(self, job, page):
        if not job:
            return self._err("任务不存在", 404)
        base = getattr(job, "_base_cache", None)
        if base is None:
            try:
                with open(job.base, encoding="utf-8") as f:
                    base = json.load(f)
            except Exception as e:
                return self._err(f"底稿不可读: {e}", 404)
            job._base_cache = base
        try:
            import fitz
            with fitz.open(job.pdf_path) as doc:
                if page < 1 or page > doc.page_count:
                    return self._err("页码越界", 404)
                r = doc[page - 1].rect
        except Exception as e:
            return self._err(f"读取页面失败: {e}", 500)
        # 坐标统一在 canonical 300dpi 像素空间里（与底稿 box 同一套）
        cw, ch = r.width / 72.0 * 300.0, r.height / 72.0 * 300.0
        rot = self._rot_of(job, page)
        if rot in (90, 270):
            # 整页摆正后宽高互换：叠加层的 viewBox 必须跟着换，否则整张图错位
            cw, ch = ch, cw
        lines = [{"box": l.get("box"), "dropped": bool(l.get("dropped")),
                  "score": l.get("score"), "text": (l.get("text") or "")[:40]}
                 for l in (base.get("lines") or []) if int(l.get("page") or 0) == page]
        tables = [{"box": t.get("box"), "source": t.get("source"),
                   "rows": len(t.get("rows") or [])}
                  for t in (base.get("tables") or []) if int(t.get("page") or 0) == page]
        # 装饰层被剔项：逐页按 kind 回传，前端按类着色（水印蓝 / 底纹紫 / 印章红）
        deco_page = (base.get("decorative") or {}).get(str(page)) or {}
        deco = []
        for r in (deco_page.get("removed") or []):
            if r.get("box"):
                deco.append({"box": r["box"], "kind": r.get("kind", ""),
                             "why": r.get("why", ""), "text": (r.get("text") or "")[:30]})
        return self._json({"ok": True, "w": cw, "h": ch,
                           "dpi": base.get("dpi") or 300,
                           "skew": self._skew_of(job, page),
                           "rot": rot,
                           "lines": lines, "tables": tables, "deco": deco})

    # -- 区域重识别（P1-3）：框选一块，只识别框内 ---------------------- #
    def _ocr_region(self, job, body):
        """只重识别前端圈出来的框（坐标 = canonical 300dpi，和左栏叠加层同一套）。

        识别结果不落盘、不改成稿：前端自己决定是把这段文字替换进某个段落、
        还是显示出来让人复制。这样"看一下框里到底是什么"永远不产生副作用。
        """
        if not job:
            return self._err("任务不存在", 404)
        if not os.path.isfile(job.base):
            return self._err("底稿还没生成，等转换完成再框选", 409)
        page = int(body.get("page") or 0)
        if page < 1:
            return self._err("页码无效", 400)
        clean = []
        for b in (body.get("boxes") or [])[:40]:
            try:
                x0, y0, x1, y1 = (float(v) for v in b)
            except (TypeError, ValueError):
                continue
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            clean.append([round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)])
        if not clean:
            return self._err("没有有效的识别框", 400)
        req = {"pdf": job.pdf_path, "page": page,
               "dpi": int(body.get("dpi") or 420),
               "skew": self._skew_of(job, page), "rot": self._rot_of(job, page),
               "boxes": clean,
               "drop_boxes": self._drop_boxes_of(job, page)}
        try:
            r = _ocr_call(req)
        except Exception as e:
            return self._err(f"重识别失败: {e}", 500)
        if not r.get("ok"):
            return self._err(r.get("error") or "重识别失败", 400)
        return self._json(r)

    def _issues(self, job):
        """把底稿里「该人看一眼」的行摊成可定位的清单。

        自检报告一直在点「第 3 页有 2 处低置信」，可界面上只有一句悬停文字，
        看到的人还得自己翻到那页逐行找——发现了问题却不告诉人去哪儿看，等于白查。
        这里回到同一份 base.json，把行级疑点逐条摊开，连页码、置信度和原行原文
        一起给出去，前端据此把人直接送到那一段。只读，不写盘，不碰成稿。
        """
        if not job:
            return self._err("任务不存在", 404)
        if not os.path.isfile(job.base):
            return self._err("这个任务还没有底稿，等转换完成再看", 409)
        try:
            with open(job.base, encoding="utf-8") as f:
                base = json.load(f)
        except Exception as e:
            return self._err(f"底稿读取失败: {e}", 500)

        items, low, dropped = _issue_items(base)
        num = _num_items(job)
        items = items + num
        items.sort(key=_issue_order)
        ack = _load_ack(job)
        for it in items:
            it["acked"] = it["key"] in ack
        open_n = sum(1 for it in items if not it["acked"])
        # 页本身糊的那几页先折起来：一行说清"先重扫"，别拿 19 行噪音占屏
        folds = _issue_folds(items, _page_quality_map(job))
        folded = sum(f["open"] for f in folds)

        # 段落级结论没有单点位置（编号重复、孤立短段），单独摆出来供通看
        notes = []
        ap = os.path.join(job.dir, "audit_summary.json")
        if os.path.isfile(ap):
            try:
                with open(ap, encoding="utf-8") as f:
                    notes = [{"title": x.get("title"), "detail": x.get("detail")}
                             for x in (json.load(f).get("issues") or [])]
            except Exception:
                notes = []
        return self._json({"ok": True, "threshold": ISSUE_THR,
                           "counts": {"total": len(items), "low": low, "dropped": dropped,
                                      "num": len(num),
                                      "acked": len(items) - open_n, "open": open_n,
                                      "folded": folded},
                           "items": items, "notes": notes, "folds": folds})

    def _ack_issues(self, job, body):
        """把「这一处我核过了」记下来。

        清单是照底稿现算的，不记进度的话刷新一次就全回到未核，人没法分批核——
        而校对本来就是今天核三页、明天接着来。这里只记「哪几条看过」，
        底稿、成稿、修订记录一概不碰。
        """
        if not job:
            return self._err("任务不存在", 404)
        if not os.path.isfile(job.base):
            return self._err("这个任务还没有底稿，等转换完成再看", 409)
        try:
            with open(job.base, encoding="utf-8") as f:
                base = json.load(f)
        except Exception as e:
            return self._err(f"底稿读取失败: {e}", 500)
        items, _low, _dropped = _issue_items(base)
        items = items + _num_items(job)
        known = {it["key"]: it for it in items}

        on = bool(body.get("ack", True))
        if body.get("all"):
            # 「全核过了」只按现算出来的清单落，不凭前端传来的键，免得存进废键
            keys = [it["key"] for it in items]
        else:
            raw = body.get("keys")
            if raw is None and body.get("key"):
                raw = [body.get("key")]
            keys = [str(k) for k in (raw or []) if k]
        if not keys:
            return self._err("没说要核哪一条", 400)
        # 只认清单里真有的键：前端换了任务、底稿重跑过，旧键写进去就是假进度
        keys = [k for k in keys if k in known]
        if not keys:
            return self._err("这条疑点已经不在清单里了，刷新一下再看", 409)

        ack = _load_ack(job)
        now = int(time.time())
        for k in keys:
            if on:
                ack.setdefault(k, {"at": now})
            else:
                ack.pop(k, None)
        try:
            _save_ack(job, ack)
        except Exception as e:
            return self._err(f"核对结果存不下来: {e}", 500)

        open_n = sum(1 for it in items if it["key"] not in ack)
        return self._json({"ok": True, "acked": keys, "on": on,
                           "counts": {"total": len(items), "open": open_n,
                                      "acked": len(items) - open_n}})

    def _editable(self, job):
        """成稿的可编辑视图：段落 + 表格单元格，带 blocks 下标供前端回填。
        text/rows 回的是「OCR 原稿 + 已有人工修订」的合并态，orig/orig_rows 才是
        原始块。这样改完保存再进来，看到的是改后的字，不是被冲掉的原文；
        前端拿 orig 做 diff，提交的仍是相对 blocks.json 的差异。
        """
        if not job:
            return self._err("任务不存在", 404)
        if not os.path.isfile(job.blocks):
            # 旧版任务没有 blocks.json：从已生成的 docx 反解一份，让老任务也能改字，
            # 而不是把人赶去重跑一遍 OCR（用户视角那是"功能坏了"）。
            blocks = self._blocks_from_docx(job)
            if not blocks:
                return self._err("成稿尚未生成，暂时无法改字", 409)
            try:
                os.makedirs(os.path.dirname(job.blocks) or ".", exist_ok=True)
                with open(job.blocks, "w", encoding="utf-8") as f:
                    json.dump(blocks, f, ensure_ascii=False, indent=1)
                job.log("编辑源缺失，已从成稿反解 blocks.json（老任务可直接改字）")
            except Exception as e:
                return self._err(f"生成编辑源失败: {e}", 500)
        try:
            with open(job.blocks, encoding="utf-8") as f:
                blocks = json.load(f)
        except Exception as e:
            return self._err(f"读取块序列失败: {e}", 500)
        edits = {"paras": {}, "cells": {}, "tables": {}}
        try:
            with open(job.edits, encoding="utf-8") as f:
                edits = json.load(f) or edits
        except Exception:
            pass
        ep = edits.get("paras") or {}
        ec = edits.get("cells") or {}
        et = edits.get("tables") or {}
        out = []
        for i, b in enumerate(blocks):
            if b.get("kind") in ("para", "heading"):
                raw = b.get("text") or ""
                out.append({"i": i, "kind": "h" if b.get("level") else "p",
                            "text": ep.get(str(i), raw), "orig": raw,
                            "level": b.get("level") or 0,
                            "page": b.get("page") or 1,
                            "edited": str(i) in ep})
            elif b.get("kind") == "table":
                raw_rows = b.get("rows") or []
                grid = _clean_grid(et.get(str(i)))
                if grid:
                    # 整表被增删过行列：以它为准，单元格改字已经揉在 grid 里了
                    rows = [list(r) for r in grid]
                else:
                    rows = []
                    for r, row in enumerate(raw_rows):
                        rows.append([ec.get(f"{i}:{r}:{c}", cell) if isinstance(cell, str) else cell
                                     for c, cell in enumerate(row)])
                out.append({"i": i, "kind": "table", "rows": rows, "orig_rows": raw_rows,
                            "page": b.get("page") or 1, "text": "",
                            "edited": bool(grid) or any(k.startswith(f"{i}:") for k in ec)})
        return self._json({"ok": True, "blocks": out, "edits": edits,
                           "count": _edits_count(job.edits),
                           "pages": job.pages,
                           "ocr_copy": os.path.isfile(job.ocr_copy)})

    def _blocks_from_docx(self, job):
        """把已生成的 docx 反解成块序列（旧任务的编辑源兜底）。

        docx 本身不带页码，但底稿 base.json 的 paragraphs 逐段记了页号；
        按文本顺序对齐一遍就能把页码还给每个块——没有页码，"右栏读到哪里、
        左栏跟到哪页"这条对照链就断了。
        """
        if not job or not os.path.isfile(job.docx):
            return []
        try:
            from docx import Document
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except Exception:
            return []
        try:
            doc = Document(job.docx)
        except Exception:
            return []

        src_paras = []
        try:
            with open(job.base, encoding="utf-8") as f:
                src_paras = json.load(f).get("paragraphs") or []
        except Exception:
            src_paras = []

        def norm(s):
            return re.sub(r"\s+", "", s or "")

        cursor, last_page = 0, 1
        out = []
        for child in doc.element.body.iterchildren():
            tag = child.tag.split("}")[-1]
            if tag == "p":
                p = Paragraph(child, doc)
                txt = (p.text or "").strip()
                if not txt:
                    continue
                # 段落顺序与底稿基本一致，给一个 12 条的滑动窗口容忍个别增删
                page = last_page
                n = norm(txt)
                for k in range(cursor, min(len(src_paras), cursor + 12)):
                    t = norm(src_paras[k].get("text"))
                    if not t or not n:
                        continue
                    a, b = n[:16], t[:16]
                    if a == b or a in t or b in n:
                        page = int(src_paras[k].get("page") or last_page)
                        cursor = k + 1
                        break
                last_page = page
                style = p.style.name or ""
                low = style.lower()
                if "heading" in low or "标题" in style:
                    m = re.search(r"(\d+)", style)
                    lvl = max(1, min(4, int(m.group(1)) if m else 1))
                    out.append({"kind": "heading", "text": txt, "level": lvl,
                                "rows": [], "page": page, "img": ""})
                else:
                    out.append({"kind": "para", "text": txt, "level": 0,
                                "rows": [], "page": page, "img": ""})
            elif tag == "tbl":
                t = Table(child, doc)
                rows = [[c.text.strip() for c in r.cells] for r in t.rows]
                out.append({"kind": "table", "text": "", "level": 0,
                            "rows": rows, "page": last_page, "img": ""})
        return out

    def _rebuild(self, job, body) -> str:
        """把 edits 落到成稿。返回错误串（空串=成功）。"""
        paras = body.get("paras") or {}
        cells = body.get("cells") or {}
        tables = body.get("tables") or {}
        # 只收"真的和原文不一样"的项，避免修订记录被空改动灌满
        try:
            with open(job.blocks, encoding="utf-8") as f:
                base = json.load(f)
        except Exception as e:
            return f"读取块序列失败: {e}"
        clean_p = {str(k): str(v) for k, v in paras.items()
                   if str(k).isdigit() and int(k) < len(base)}
        # 整表重排（增删行列）：键是块下标，值是整张表的网格
        clean_t = {}
        for k, v in tables.items():
            k = str(k)
            if not k.isdigit():
                continue
            bi = int(k)
            if bi >= len(base) or base[bi].get("kind") != "table":
                continue
            grid = _clean_grid(v)
            if grid:
                clean_t[k] = grid
        clean_c = {}
        for k, v in cells.items():
            parts = str(k).split(":")
            if len(parts) != 3 or not all(p.isdigit() for p in parts):
                continue
            bi, r, c = (int(x) for x in parts)
            if bi >= len(base) or base[bi].get("kind") != "table":
                continue
            if str(bi) in clean_t:
                continue        # 这张表整表重排过了，改字已经揉进网格，别再按旧下标改一遍
            rows = base[bi].get("rows") or []
            if r < len(rows) and c < len(rows[r]):
                clean_c[str(k)] = str(v)
        if not clean_p and not clean_c and not clean_t:
            # 全清空 = 回退到 OCR 原稿
            return self._reset_edits(job) or ""
        # 首次修订前留 OCR 原稿：之后无论怎么改都能一键回到机器稿
        if not os.path.isfile(job.ocr_copy) and os.path.isfile(job.docx):
            try:
                shutil.copy2(job.docx, job.ocr_copy)
            except Exception as e:
                return f"备份 OCR 原稿失败: {e}"
        tmp = job.edits + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"paras": clean_p, "cells": clean_c, "tables": clean_t},
                      f, ensure_ascii=False, indent=1)
        os.replace(tmp, job.edits)
        cmd = [_py(), os.path.join(SCRIPTS, "apply_edits.py"),
               "--blocks", job.blocks, "--edits", job.edits,
               "-o", job.docx, "--log", job.changelog]
        if (job.opts or {}).get("format") == "md":
            cmd += ["--md", job.md]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=180)
        except Exception as e:
            return f"重建失败: {e}"
        if r.returncode != 0:
            tail = (r.stderr or r.stdout or b"").decode("utf-8", "replace").strip().splitlines()
            return "重建失败: " + (tail[-1] if tail else f"退出码 {r.returncode}")
        job.log((r.stdout or b"").decode("utf-8", "replace").strip())
        return ""

    def _save_edits(self, job, body):
        if job.status in ("running", "queued"):
            return self._err("任务正在转换，等完成后再改", 409)
        err = self._rebuild(job, body)
        if err:
            return self._err(err, 400)
        job.save()
        return self._json({"ok": True, "job": job.snapshot(),
                           "count": _edits_count(job.edits)})

    def _reset_edits(self, job) -> str:
        """清空修订：拿回 OCR 原稿，删掉修订记录。返回错误串。"""
        try:
            if os.path.isfile(job.ocr_copy):
                shutil.copy2(job.ocr_copy, job.docx)
            elif os.path.isfile(job.blocks):
                # 没有备份（比如从没改过）就按 blocks 重印一遍，效果等价
                subprocess.run([_py(), os.path.join(SCRIPTS, "apply_edits.py"),
                                "--blocks", job.blocks, "-o", job.docx],
                               capture_output=True, timeout=180)
            if (job.opts or {}).get("format") == "md" and os.path.isfile(job.blocks):
                subprocess.run([_py(), os.path.join(SCRIPTS, "apply_edits.py"),
                                "--blocks", job.blocks, "-o", job.md],
                               capture_output=True, timeout=180)
            for p in (job.edits, job.changelog):
                if os.path.isfile(p):
                    os.remove(p)
        except Exception as e:
            return f"回退失败: {e}"
        job.save()
        return ""

    def _docx_blocks(self, job):
        if not job:
            return self._err("任务不存在", 404)
        if not os.path.isfile(job.docx):
            return self._err("成稿尚未生成", 404)
        try:
            from docx import Document
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except Exception as e:
            return self._err(f"读取 docx 失败: {e}", 500)
        doc = Document(job.docx)
        blocks, buf = [], []
        body = doc.element.body
        for child in body.iterchildren():
            tag = child.tag.split("}")[-1]
            if tag == "p":
                p = Paragraph(child, doc)
                txt = (p.text or "").strip()
                if not txt:
                    continue
                style = (p.style.name or "").lower()
                kind = "h" if ("heading" in style or "标题" in style) else "p"
                buf.append({"kind": kind, "text": txt})
            elif tag == "tbl":
                t = Table(child, doc)
                rows = []
                for r in t.rows:
                    rows.append([c.text.strip() for c in r.cells])
                buf.append({"kind": "table", "rows": rows})
        blocks = buf
        return self._json({"ok": True, "blocks": blocks, "count": len(blocks)})


# --------------------------------------------------------------------------- #
# 清空任务
# --------------------------------------------------------------------------- #
def clear_jobs() -> dict:
    """删掉 work/<8位id>/ 下的全部产物，返回 {ok, deleted, kept, failed, left}。

    两条硬约束，宁可少删不可错删：
    1. 只删 WORK_DIR 的**直接子目录**、名字是 8 位十六进制、目录内有 job.json——
       与 _load_existing 的识别口径完全一致，别的目录（_uploads、_resultcache、
       用户自己丢进来的东西）一律不碰；
    2. running / queued 的先取消、这一轮不删（子进程可能还占着文件句柄），
       让用户等它落定再清一次，比删一半留个残局好。
    """
    import shutil
    with JOBS_LOCK:
        jobs = list(JOBS.values())
    deleted, kept, failed = [], [], []
    for j in jobs:
        if j.status in ("running", "queued"):
            j.cancel()
            kept.append(j.id)
            continue
        d = os.path.abspath(j.dir)
        if not (re.match(r"^[0-9a-f]{8}$", os.path.basename(d))
                and os.path.dirname(d) == os.path.abspath(WORK_DIR)
                and os.path.isfile(os.path.join(d, "job.json"))):
            failed.append(os.path.basename(d))
            continue
        try:
            shutil.rmtree(d)
        except Exception as e:
            failed.append(f"{os.path.basename(d)}: {e}")
            continue
        deleted.append(j.id)
        with JOBS_LOCK:
            JOBS.pop(j.id, None)
        LAYOUTS.pop(j.id, None)      # 任务没了，它的版式记忆也不能留着配给别人
    return {"ok": True, "deleted": len(deleted), "kept": kept,
            "failed": failed, "left": len(JOBS)}


# --------------------------------------------------------------------------- #
# 启动
# --------------------------------------------------------------------------- #
def _load_existing():
    if not os.path.isdir(WORK_DIR):
        return
    for name in os.listdir(WORK_DIR):
        meta = os.path.join(WORK_DIR, name, "job.json")
        if not (re.match(r"^[0-9a-f]{8}$", name) and os.path.isfile(meta)):
            continue
        try:
            d = json.load(open(meta, encoding="utf-8"))
            pdf = os.path.join(WORK_DIR, name, d.get("filename") or "input.pdf")
            if not os.path.isfile(pdf):
                continue
            j = Job(name, d.get("filename"), pdf, d.get("opts") or {})
            j.status = d.get("status") if d.get("status") in ("done", "error", "canceled") else "error"
            j.stage = d.get("stage") or "历史任务"
            j.progress = 100.0 if j.status == "done" else d.get("progress", 0)
            j.pages = d.get("pages") or 0
            j.elapsed = d.get("elapsed", 0)
            j.summary = d.get("summary") or {}
            j.logs = d.get("logs") or []
            j.error = d.get("error") or ""
            j.t0 = float(d.get("created_ts") or (time.time() - float(d.get("elapsed") or 0)))
            # 老任务没把版式摘要写进 job.json：从 layout.json 补一份，列表上才看得见
            if not j.summary.get("layout"):
                lp = os.path.join(WORK_DIR, name, "layout.json")
                if os.path.isfile(lp):
                    try:
                        with open(lp, encoding="utf-8") as lf:
                            lrec = json.load(lf)
                        j.summary["layout"] = {"desc": lrec.get("desc"),
                                               "source": lrec.get("applied")}
                    except Exception:
                        pass
            # 老任务同理：体检/能力边界的结论在各自文件里，列表上要显示就得补进内存
            if not j.summary.get("quality") and os.path.isfile(j.quality):
                j.summary["quality"] = _quality_summary(j.quality)
            if not j.summary.get("limits") and os.path.isfile(j.limits):
                j.summary["limits"] = _limits_summary(j.limits)
            JOBS[name] = j
        except Exception:
            continue


def _port_busy(host: str, port: int, timeout: float = 0.35) -> bool:
    """端口上是否已经有人在服务。

    必须有这道检查：`ThreadingHTTPServer.allow_reuse_address` 默认是 1（Windows 的
    SO_REUSEADDR），**两个进程能同时绑同一个端口**，请求随机落到其中一个——
    表现就是"改了代码没生效"和"后台启动跑了几分钟才退出 1"，都不像端口冲突。
    所以宁可先探一下，别让它悄悄分成两个服务。
    """
    try:
        with socket.create_connection((host or "127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def _port_owner(port: int) -> str:
    """占用端口的 PID（只为把话说清楚）；拿不到就返回空串。"""
    try:
        import subprocess
        out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True,
                             timeout=6, errors="ignore").stdout
        for line in out.splitlines():
            if f":{port} " in line and "LISTENING" in line.upper():
                return (line.split() or [""])[-1]
    except Exception:
        pass
    return ""


def main():
    ap = argparse.ArgumentParser(description="PDF→Word 本地工作台")
    ap.add_argument("--port", type=int, default=9800)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--open", action="store_true", help="启动后打开浏览器")
    args = ap.parse_args()

    if _port_busy(args.host, args.port):
        pid = _port_owner(args.port)
        print(f"端口 {args.port} 上已经有工作台在跑"
              + (f"（PID {pid}）" if pid else "") + "。")
        print("直接用那个，或先停掉它再启：")
        print(f'  taskkill //PID {pid or "<PID>"} //F')
        return 2

    _load_existing()
    _load_layouts()
    _ensure_workers()
    if not os.path.isfile(os.path.join(WEB_DIR, "index.html")):
        print("ERROR: 缺少 web/index.html")
        return 2
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    url = f"http://{args.host}:{args.port}/"
    print("=" * 58)
    print("  文从字顺 · PDF 转 Word 本地工作台")
    print(f"  地址:  {url}")
    print(f"  引擎:  {_py()}")
    print(f"  任务:  {WORK_DIR}")
    print("  关闭窗口或 Ctrl+C 结束服务")
    print("=" * 58)
    if args.open:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    return 0


if __name__ == "__main__":
    sys.exit(main())
