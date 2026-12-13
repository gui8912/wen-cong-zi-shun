# 工作流算法与踩坑备忘

## 一、为什么是一条流水线，而不是"选一个大模型"

PDF→Word 拆成四个独立环节，没有任何单一模型能全包：

1. **识字** = OCR 模型（PP-OCRv6），本地最强中文印刷体开源
2. **去页眉页码 / 段落不断行** = 版面坐标规则 + 行聚合算法，不是模型活
3. **表格结构** = 表格结构识别模型（SLANETPLUS），不是文字识别模型
4. **出 Word** = python-docx 排版

文字大模型（含本机 Qwen3-4B）看不了图；视觉大模型按硬规则不碰云端，且会"重述"内容、打乱顺序、拆坏表格，不适合公文/法规类精确转换。

## 二、环境升级记录（2026-12-13）

在 `D:\OCR\env`（Python 3.12.10）安装验证：
- `rapid-table==3.0.2`（腾讯源 `https://mirrors.cloud.tencent.com/pypi/simple`，官方/阿里源也有）
- SLANETPLUS 权重 `slanet-plus.onnx`（7.4MB）首次联网下载到 `D:\OCR\env\Lib\site-packages\rapid_table\models\`，之后离线
- `opencv-python 5.1.0.95`（与原 headless 5.0.0.93 共存，cv2 实际加载 5.1.0）
- `python-docx==1.2.0`（+ lxml 6.2.1）

## 三、踩过的坑（务必记住）

### 包名
- 正确：pip 包名 `rapid-table`，import 名 `rapid_table`
- 错误：`rapidtable`（不存在，各源都报 No matching distribution）

### 版本配对
- `rapid-table 2.x/3.x` ↔ `rapidocr >= 3.0`
- `rapid-table 1.x` ↔ `rapidocr 2.x`
- `rapid-table 0.x` ↔ 老包名 `rapidocr_onnxruntime`
- 不匹配会 ImportError 或参数报错

### 返回字段
- rapid_table v3 是 batch 接口，字段是 `pred_htmls`（复数，list of HTML str）
- 旧教程的 `out.pred_html` 取不到值（会打印空）
- rapidocr v3 返回 `RapidOCROutput`：`res.boxes / res.txts / res.scores`，不是旧版二元组

### numpy 数组不能用 `or`
- `getattr(res, "boxes", None) or []` 在 boxes 是 numpy 数组时抛
  `ValueError: truth value of array is ambiguous`
- 必须用 `_as_list()` 显式转换：None→[]，ndarray→.tolist()，其它→list()

### 表格检测：交叉点膨胀法失败 → 改投影法
- 初版用"横线∩竖线→膨胀→连通域"，对细线表格失败：交叉点仅 436px 分散，膨胀后连不成大区域，检出 0 个表格
- 正解：投影法
  - 横线：形态学开运算，结构元 `(w//12, 1)`，横向投影取 ≥20% 宽度的连续段 → 6 条横线全检出
  - 竖线：结构元 `(1, h//80)`，**必须短于典型行高**（初版 `h//30≈117px` > 行高 100px，把竖线切断，检不出）
  - 竖线投影取 ≥4% 高度的连续段 → 5 条竖线全检出
  - ≥3 横线 + ≥2 竖线 → 取包围盒为表格区

### 段落顺序错乱
- 只按 y0 排序会把不同页的同位置段落聚在一起（企业×3、质量×3…）
- 正解：Block 记录页码，按 `(page, y0)` 排序

### 文字层判定
- ~~`_has_text_layer` 用中文字符数 ≥40 或总字符数 ≥80 判定~~ **已废弃**：文字层路径整体禁用（见 §六 6.5）。

## 四、实测结果

回归基线（2026-12-13 改造后，5 个样本 + 1 个恶意样本）：

| 样本 | 页 | 结果 | 说明 |
|---|---|---|---|
| 扫描型（页眉+页码+3段+5×4有线表） | 3 | `paras=9 tables=3 dropped=9` 17.3s | 与改造前完全一致，无回归 |
| 文字层型（2页英文+有线表） | 2 | `paras=8 tables=2(3×4) dropped=0` 10.5s | 强制 OCR 后表格恢复第4列（修复 bbox 截断） |
| **无线表**（1页：2段+无框线4列表+2段） | 1 | `paras=4 tables=1(5×4) dropped=2` 4.3s | 表格位置正确插在两段之间 |
| **双栏**（2页：中间竖线+左右各4行） | 2 | `paras=9 columns=2 splits=[1244] dropped=4` 5.8s | 左栏→右栏顺序正确，不再串栏 |
| **章扉页大标题**（第1页大字号标题+小页眉） | 2 | `paras=6 dropped=3` 5.5s | 大标题**保留**，小页眉删除 |
| 恶意样本（白字+2pt字+注入句） | 1 | `hidden=2 injection=1 exit=1` | 隐藏文字检出，注入标记不执行 |

早期基线（改造前，仅存对照）：3 页扫描型 `paras=9 tables=3 dropped=9` 16.1s。

## 五、rapid_table API 速查

```python
from rapidocr import RapidOCR
from rapid_table import RapidTable, RapidTableInput, ModelType
ocr = RapidOCR()
rt = RapidTable(RapidTableInput(model_type=ModelType.SLANETPLUS))
res = ocr(img)                          # img: 路径 / numpy RGB / bytes
ocr_results = [(res.boxes, res.txts, res.scores)]
out = rt(img, ocr_results=ocr_results)
html = out.pred_htmls[0]                # <table>...</table>
```

`ModelType`：`SLANETPLUS`（默认，7.4MB）、`PPSTRUCTURE_ZH`、`PPSTRUCTURE_EN`、`UNITABLE`（需 torch，精度最高，CPU ~6s/张）。

HTML→行列：脚本内 `_TableParser`（html.parser 标准库）解析 `<tr>/<td>`，处理 colspan，转 `List[List[str]]` 喂给 python-docx。

## 六、2026-12-13 重大改造：强制 OCR + 交付校验

用户明确两条硬要求：①原 PDF 文字层多数有问题，每次必须强制 OCR 忽略文字层；②提交前校验，复杂页面逐行校验。改造如下。

### 6.1 强制 OCR + medium 引擎
- 每页都走 OCR。OCR 引擎从 whl 内置 **small** 模型切到 **PP-OCRv6 medium**（det 59MB + rec 73MB，线程12），与 `D:\OCR\ocr_cli.py` 一致。实测置信度普遍 1.000，small→medium 精度明显提升；代价是速度 16s→18s（3页）。
- 坑：`RapidOCR()` 默认加载 `_det_small/_rec_small`，必须传 `params` 指定 `Det/Rec.model_path` 和 `ModelType.MEDIUM`、`OCRVersion.PPOCRV6` 才用 medium。

### 6.5 文字层开关彻底移除（2026-12-13 晚，用户决定）
- 用户原话：**"我还是倾向于强制 OCR，不要采纳原文的文本层，因为在网络下载的版本，可能其识别精度很差。"**
- 因此 `--use-text-layer` / `--min-text` 两个参数**删除**，`process_text_page()` 与 `_has_text_layer()` 保留但标注 DEPRECATED、永不被调用。
- 设计理由（重要，别回退）：一个"信任文字层"的开关，一旦被谁打开就会静默产出错字，比没有开关更危险。宁可永远慢一点、永远多花 OCR 时间。
- 副作用与对策：文字型 PDF 也不再 0.2 秒直取，改为约 5 秒/页 OCR。**唯一"用文字层的地方"是几何信息**——`find_tables()` 的矢量框线可当表格位置提示，但不采信其文字内容；当前实现未启用该提示，留作后续可选。

### 6.2 交付前自检（audit.py）
借鉴豆包 `scanned-pdf-ocr` 的 `audit_check.py`。检查项：页眉页码残留 / 孤立短段（<6字非标题）/ 编号重复 / 低置信行（score<0.9）/ 疑似断行未合并。退出码 0=干净、1=有疑点。负向测试（故意造页眉残留+孤立短段+低置信）准确抓出 3 类问题。

### 6.3 逐行复核（verify_lines.py）
硬约束：主动通道下不能看图（本地文本模型看不了图、云端多模态默认被禁）。替代方案=**双路径 OCR 交叉比对**：
- 底稿路径：原图直接 OCR（`pdf_to_word.py --audit-json` 产出，每行带 score/box/dropped）
- 复核路径：灰度去底色（闭运算估背景 + 除法归一化）后再 OCR
- 按 (page, y中心, x中心) 就近配对，difflib 相似度 <0.75 或低置信或复核多出行 → 存疑清单

踩坑：
- 初版复核 side=2400 导致坐标放大 1.5 倍配对全失败（v_only=69）→ 改回同尺度 300DPI + 同 side，差异改由预处理制造
- 第二版章节标题/页眉被当"复核多出行"误报 → 复核时按 audit 底稿的 dropped 文本集合统一排除，v_only 降到 0
- 最终：pairs=15 v_only=0 doubts=0，退出码0

### 6.4 借鉴豆包 scanned-pdf-ocr 的哪些口径（用户要求评估）
**采纳**：
- 不采信文字层 / 文字层只做定位 → 已是本 skill 铁律1
- 生成后必自检、存疑落清单 → 落地为 audit.py + verify_lines.py
- 孤立短段 '<6字非标题' 判据、续段不拆断句 → 写入 audit.py
- 错字只按原图改、不臆改、不补写；存疑分类（错词/上标/残段/碎片/叠字/归属存疑）→ 写入复核口径
- 断点续接、分批交付 → 写入 SKILL.md

**未采纳（及原因）**：
- "分批看图誊录 content.json"：豆包依赖多模态看图，本机硬规则禁止上传云端、本地文本模型看不了图 → 改用双路径 OCR 交叉比对（高精度档则在用户授权下由我逐页看图）
- "manifest 页型扫描 / build_template.py 骨架"：本 skill 用单文件脚本自动完成，无需人工分批誊录
- PPStructureV3 / 图内文字转写：更重、需 paddle，且图片保留未集成 → 列为未来升级

## 七、GitHub 调研移植记录（2026-12-13 晚，P0/P1/P2 全做）

用户拍板：P0+P1+P2 全做，且**坚持强制 OCR、不采纳文字层**（"按页难度路由"因与之冲突，明确不做）。

### 7.1 移植清单与许可证

| 移植项 | 来源文件 | 许可 | 落地位置 | 改动要点 |
|---|---|---|---|---|
| 无线表多候选网格 + 五项打分 | marker `marker/processors/table_recon.py`（© Datalab） | Apache-2.0 | `scripts/borderless_table.py`（新文件，保留版权头） | 输入 pdftext 字符 span → OCR 检测框；点常量（2.5pt / 2.5×列宽 / 200pt）→ 相对行高/列宽；XML/HTML 输出 → 行列表；新增独立准入闸门 |
| 断行合并双指标 | marker `marker/processors/line_merge.py` | Apache-2.0 | `pdf_to_word.py::lines_to_paragraphs` | 原为"同一行内片段横向合并"（垂直重叠 0.8 + 水平交集），转置为"跨行纵向聚段"（行距比 + 水平交集） |
| 页眉"移到页顶"而非删 | marker `marker/processors/page_header.py` | Apache-2.0 | `pdf_to_word.py::_drop_header_footer` | 改为分级判定：真页眉删 / 大字号标题顶置 |
| 竖分隔线切栏 | docling `models/postprocessing/reading_order_rb.py`（© IBM） | MIT | `pdf_to_word.py::_detect_column_splits` | 只取"≥45% 页高的竖线 + 两侧各有 ≥3 行"这一确定性子集，未移植图论排序 |
| 隐藏文字 / 提示注入标记 | jztan/pdf-mcp | MIT | `audit.py::scan_hidden_text / scan_injection` | 本地 PyMuPDF 实现（白字/2pt/页外/Tr=3；7 条注入正则） |

**未移植**：MinerU 的"按页伪置信度回退"（与强制 OCR 冲突）、liteparse 的"复杂度路由"（同上）、vitali84 的分级策略（同上）、PageIndex 的 vectorless 检索（与转换无关）。

### 7.2 关键技术坑（这次踩的）

1. **`_score_grid` 是网格选择器，不是表格判定器**。marker 能拿它选网格，是因为 layout 模型已经告诉它"这块是表"。我没有 layout 模型，直接拿 score 当"是否表格"判据 → 正文段落也拿到 0.92 分，全部被误判成表。
   → 解法：**独立的准入闸门 `looks_like_table()`**，真正的区分信号是**行内 token 间隙 / 行高**（表格单元格间隙 ≥ 约 1.15 倍行高，正文词间距远小于此）+ 列数 ≥3。实测：正例 4 列 gap 比 10.5 通过；正文切碎 gap 比 0.24 拒绝；列表 0.74 拒绝；两列目录 gap 比 6.9 但 k=2 被列数门槛拒绝。
2. **退化表头带吞正文**。`_find_header_band` 找不到"数字占多数的行"时，marker 退化用"第一个多 token 行"，把上方正文全吞成表头。→ 解法：无数字转换时**不使用表头带**，直接以第一行数据当表头。
3. **表格右边界取竖线位置 → 截掉最后一列**。开放式右边界（只有左框线+行线）的表很常见，最右竖线根本不存在。→ 解法：x 范围改用**表格带内横线的实际跨度**，并用竖线位置取并集兜底。实测文字层样本的 4 列表从 3 列恢复成 4 列。
4. **段落误合并的根因不是 gap 而是框高**。英文 OCR 框会为 g/y/p 的下伸部加高，导致 `gap = y0-next - y1-prev` 偏小 → 三句挤成一段。→ 解法：改用**行基线节距比** `(y0_next - y0_prev)/中位行高 < 1.65`。实测中文 1.55（合并✓）、英文 2.17（分段✓）。
5. **多栏页顶部正文行被当页眉删掉**。双栏页面每栏第一行都在 10% 页高以内且跨页重复 → 命中页眉规则。→ 解法：**同高度有另一栏并列行**即判定为正文（页眉在水平方向是孤立的）。
6. **单页文档没有跨页重复信号**，页眉永远删不掉。→ 解法：补偿规则——仅对"该页最顶行 + 位于 4.5% 页高内 + 字号不大于正文 + 不像标题 + 无并列栏行"者删除。
7. `_grid_width(rows)` 的入参约定曾与调用点不一致（三元组 vs spans 列表），触发 `TypeError: cannot unpack non-iterable float object`。改参数注释明确约定后解决。

### 7.3 参数变更
- 删除：`--use-text-layer`、`--min-text`
- 新增：`--no-borderless`（关闭无线表自动重建）、`audit.py --no-security-scan`
- 保留：`--table-pages`（2 列无线表必须用它）、`--table-mode`、`--fast-ocr`、`--audit-json`、`--debug`

## 八、未来可选升级

- 跨页表自动合并（最影响体验的缺口，需真实跨页样本）
- 无线表 2 列自动识别（需要更强的"列表 vs 表格"判别信号，当前靠 `--table-pages` 兜底）
- 无分隔线多栏（空白分栏）的切栏
- 精度优先：换 UNITABLE 模型（约 500MB，需 torch）
- 图片保留：检测图片区域，裁剪嵌入 Word（目前图片内文字会丢）
- 真正看图：若放开本地多模态，可用 Qwen-VL 本地版做逐页看图复核，替代双路径 OCR
