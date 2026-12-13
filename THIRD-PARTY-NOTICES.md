# 第三方代码声明

本项目以 MIT 许可发布（见 `LICENSE`）。下列模块在实现上移植或改写了第三方开源代码，
其原始许可继续适用于相应部分。分发本项目时，除 `LICENSE` 外须一并保留本文件。

## Apache License 2.0

**datalab-to/marker** — https://github.com/datalab-to/marker （Copyright (c) Datalab）

| 本项目文件 | 来源文件 | 改动 |
|---|---|---|
| `scripts/borderless_table.py` | `marker/processors/table_recon.py` | 网格候选、五项打分、leader 过滤、符号列合并、折行附着的思路移植。输入由 pdftext 字符 span 改为 OCR 检测框；点值常量改为相对行高/列宽；PDF 分词器与 HTML 输出替换为行列表输出，并另设独立的"是否表格"准入闸门（原 `_score_grid` 只是网格选择器，不是表格判定器） |
| `scripts/pdf_to_word.py`（`lines_to_paragraphs`） | `marker/processors/line_merge.py` | "交集百分比 + 重叠比"双指标，由"同一行内片段横向合并"转置为"跨行纵向聚段" |
| `scripts/pdf_to_word.py`（页眉分级） | `marker/processors/page_header.py` | "移到页顶而非删除"的策略，改为分级处理：真页眉删除、大字号标题顶置保留 |

Apache License 2.0 全文：http://www.apache.org/licenses/LICENSE-2.0

## MIT

**docling-project/docling** — https://github.com/docling-project/docling （Copyright (c) IBM）

| 本项目文件 | 来源文件 | 改动 |
|---|---|---|
| `scripts/pdf_to_word.py`（`_detect_column_splits`） | `docling/models/postprocessing/reading_order_rb.py` | 仅取"近满页高竖线切栏"这一确定性子集，未移植其图论阅读顺序排序 |

**jztan/pdf-mcp** — https://github.com/jztan/pdf-mcp

| 本项目文件 | 来源文件 | 改动 |
|---|---|---|
| `scripts/audit.py`（`scan_hidden_text` / `scan_injection`） | 项目内隐藏文字与提示注入检测逻辑 | 改为本地 PyMuPDF 实现，只标记、不执行 |

## 模型权重

本项目不内嵌任何模型权重。运行时会按需下载：

- **PP-OCRv6**（PaddleOCR / RapidOCR 生态）— Apache License 2.0
- **SLANetPlus**（rapid-table / PaddleOCR 生态）— Apache License 2.0

权重下载后的使用条款以各上游仓库为准。
