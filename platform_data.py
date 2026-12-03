"""FAQ catalog and local CSV, TSV and spreadsheet imports."""

from html import escape
from pathlib import Path

import gradio as gr
import pandas as pd

from faq_api import FAQApiClient, FAQApiError
from training_data import TrainingArtifacts
from training_page import build_augmentation_workspace, build_split_workspace, note, section, stat, table

FAQ_PAGE_SIZE = 8


def excerpt(value: str, width: int = 78) -> str:
    collapsed = " ".join(value.split())
    return collapsed if len(collapsed) <= width else collapsed[:width] + "…"


def build_import_workspace(api: FAQApiClient, source: str) -> None:
    faq = source == "faq"
    fields = ("faq_id", "question", "answer") if faq else ("question1", "question2", "is_duplicate")
    names = ("FAQ 编号", "标准问题", "标准答案") if faq else ("问题一", "问题二", "是否重复")
    title = "导入预览与清洗检查" if faq else "Quora Question Pairs"
    caption = ("本地 CSV 或 Excel（.xlsx）。清洗结果保存在独立目录，主 FAQ 目录仍显示原 500 条。"
               if faq else "可选实验数据源，支持本地 CSV、TSV 或 Excel（.xlsx）。")
    panel_id = "import-preview" if faq else "quora-import"
    status_id = "csv-preview-status" if faq else "quora-import-status"

    def process(file, *columns, save=False):
        if not file:
            return note("请选择本地文件。"), [], [], [], ""
        mapping = {field: value.strip() for field, value in zip(fields, columns, strict=True) if value and value.strip()}
        try:
            result = api.import_dataset(source, Path(file), mapping, save=save)
        except (OSError, FAQApiError) as error:
            return note(f"导入失败。{error}"), [], [], [], ""
        counts = result["counts"]
        stats = [("导入前", result["rows"]), ("清洗后", result["kept"]), ("排除记录", result["excluded"]),
                 ("必填空值", counts["empty"]), ("重复文本", counts["duplicate_pairs"]),
                 ("格式或标签异常", counts["anomalies"])]
        if faq:
            stats.append(("重复编号", counts["duplicate_ids"]))
        else:
            stats.extend([("标签冲突", counts["label_conflicts"]), ("正样本", counts["positive"]),
                          ("负样本", counts["negative"])])
        header = note("识别到的列 · " + "、".join(result["columns"]))
        field_map = note("实际映射 · " + "、".join(f"{key} ← {value}" for key, value in result["mapping"].items()))
        cards = '<div class="training-stat-grid">' + "".join(stat(label, str(value)) for label, value in stats) + "</div>"
        if result["id"]:
            summary = note(f"已保存 {result['kept']} 条有效记录，异常明细同时写入本机。")
        elif save:
            summary = note("未发现可保存的有效记录。")
        else:
            summary = note("清洗预览 · 异常最多展示 100 条，有效记录最多展示 10 条。")
        return (header + field_map + cards + summary, result["issues"], result["preview"], result["raw_preview"],
                result["location"] or "")

    with gr.Accordion(title, open=False, elem_id=panel_id, elem_classes=["training-accordion"]):
        gr.HTML(section("导入本地 FAQ" if faq else "导入本地 Quora 实验文件", caption), padding=False)
        upload = gr.File(label="选择本地 FAQ 文件" if faq else "选择本地 Quora 文件", type="filepath",
                         file_types=[".csv", ".xlsx"] if faq else [".csv", ".tsv", ".xlsx"],
                         elem_id="platform-csv" if faq else "platform-quora")
        with gr.Accordion("字段映射", open=False):
            with gr.Row():
                columns = [gr.Textbox(label=f"{label}对应的源列", placeholder=f"留空自动识别 {field}")
                           for field, label in zip(fields, names, strict=True)]
        with gr.Row():
            check = gr.Button("检查 CSV / Excel" if faq else "检查 Quora 文件", size="sm", elem_classes=["training-action"])
            apply = gr.Button("应用导入及清洗" if faq else "导入并清洗 Quora", variant="primary",
                              size="sm", elem_classes=["training-action"])
        status = gr.HTML(note("等待选择文件。"), padding=False, elem_id=status_id)
        issues = table(["起始行", "源编号", "异常", "文本一", "文本二"], [], "csv-issues" if faq else "quora-issues",
                       widths=[90, 120, 172, 218, 225], pinned=1)
        with gr.Tabs():
            with gr.Tab("清洗后样例"):
                clean = table(list(names), [], "csv-clean-preview" if faq else "quora-clean-preview",
                              widths=[185, 240, 285], pinned=1)
            with gr.Tab("导入前样例"):
                raw = table(list(names), [], widths=[185, 240, 285], pinned=1)
        destination = gr.Textbox(label="本地保存目录", interactive=False)
        inputs, outputs = [upload, *columns], [status, issues, clean, raw, destination]
        check.click(process, inputs, outputs, api_visibility="private")
        apply.click(lambda *args: process(*args, save=True), inputs, outputs, api_visibility="private")
        upload.clear(lambda: (note("等待选择文件。"), [], [], [], ""), outputs=outputs, api_visibility="private")


def build_data_workspace(api: FAQApiClient, data: TrainingArtifacts, demo: gr.Blocks) -> None:
    build_import_workspace(api, "faq")
    quality = data.quality
    with gr.Column(elem_id="catalog-distribution", elem_classes=["training-surface"]):
        gr.HTML(section("知识库概览", "当前语料来自已归档的中文保险 FAQ。"), padding=False)
        catalog_stats = gr.HTML(note("正在读取系统总览…"), padding=False, elem_id="catalog-stats")
        categories = gr.HTML(padding=False, elem_id="catalog-category-plot")
        with gr.Accordion("问题与答案长度", open=False, elem_classes=["training-accordion"]):
            gr.HTML(note("长度按本地原始 FAQ 的字符数统计。"), padding=False)
            with gr.Row(elem_classes=["training-charts"]):
                question_plot, answer_plot = [
                    gr.BarPlot(x="区间起点", y="条数", title=f"{label}长度分布", x_title="字符数",
                               tooltip="all", height=205, min_width=0, show_label=False)
                    for label in ("问题", "答案")
                ]
        with gr.Accordion("样本比例与问题词频", open=False, elem_classes=["training-accordion"]):
            exploration = gr.HTML(note("正在读取本地数据统计…"), padding=False, elem_id="dataset-exploration")
            with gr.Row(elem_classes=["training-charts"]):
                sample_plot = gr.BarPlot(x="标签", y="数量", title="原始三集合样本比例", min_width=180,
                                         height=235, tooltip="all", show_label=False)
                word_plot = gr.BarPlot(x="词语", y="次数", title="FAQ 问题高频词", min_width=180,
                                       height=235, tooltip="all", show_label=False)
            gr.HTML(note("词频来自本机 jieba 分词，统计长度至少 2 个字符的词。"), padding=False)

            def explore():
                try:
                    info = api.dataset_statistics()
                except FAQApiError as error:
                    return note(str(error)), None, None, None, None
                length = info["question_length"]
                answer_length = info["answer_length"]
                before = info["before_cleaning"] if info["before_cleaning"] is not None else "原始输入缺失"
                text = (f"清洗前 {before} · 清洗后 {info['cleaned_faq']} 条 · 正样本 {info['positive']} · "
                        f"负样本 {info['negative']} · 问题 {length['min']}–{length['max']} 字，平均 {length['mean']:.1f} 字。"
                        f"答案 {answer_length['min']}–{answer_length['max']} 字，平均 {answer_length['mean']:.1f} 字。")
                labels = pd.DataFrame([["正样本", info["positive"]], ["负样本", info["negative"]]], columns=["标签", "数量"])
                terms = pd.DataFrame(info["frequencies"], columns=["词语", "次数"])
                histograms = [pd.DataFrame(field["distribution"], columns=["区间起点", "条数"])
                              for field in (length, answer_length)]
                return note(text), labels, terms, *histograms

            demo.load(explore, outputs=[exploration, sample_plot, word_plot, question_plot, answer_plot],
                      api_visibility="private")

    with gr.Column(elem_id="catalog-browser", elem_classes=["training-surface"]):
        gr.HTML(section("FAQ 分类浏览", "按编号或关键词搜索。点击记录查看完整答案。"), padding=False)
        with gr.Accordion("FAQ 字段含义", open=False):
            table(["字段", "含义"], [
                ["faq_id", "唯一 FAQ 编号"], ["category", "保险业务类别"], ["question", "标准问题"],
                ["answer", "标准答案全文"], ["source_file", "来源文件标识"],
                ["source_record", "来源记录编号"], ["source_reference", "来源标题或附加引用"],
            ], widths=[180, 320], pinned=1)
        with gr.Row(elem_classes=["platform-controls"]):
            keyword = gr.Textbox(label="FAQ 关键词", placeholder="例如 FAQ-0001 或 生育保险", min_width=150,
                                 elem_id="platform-faq-keyword")
            category = gr.Dropdown([("全部类别", "")], value="", label="保险类别", min_width=150, elem_id="faq-category")
            submit = gr.Button("搜索数据", variant="primary", scale=0, min_width=95)
        browser = table(["FAQ 编号", "类别", "标准问题", "答案摘要"], [], "platform-faq-table",
                        widths=[112, 144, 243, 347], pinned=1)
        with gr.Row(elem_classes=["platform-pager"]):
            pager = gr.HTML(note("正在请求本机知识库…"), padding=False, elem_id="platform-faq-page")
            prev = gr.Button("上一页", size="sm", scale=0, min_width=70, interactive=False)
            next_page = gr.Button("下一页", size="sm", scale=0, min_width=70, interactive=False)
        detail = gr.HTML(padding=False, elem_id="platform-faq-detail")
        page = gr.State(1)
        filters = gr.State(("", ""))

        def fetch(query: str, selected: str, number: int):
            try:
                result = api.list_faq(number, FAQ_PAGE_SIZE, query or "", selected or "")
            except FAQApiError as error:
                return [], number, note(str(error)), gr.update(interactive=False), gr.update(interactive=False)
            last = max(1, (result.total + result.page_size - 1) // result.page_size)
            rows = [[item.faq_id, item.category or "未分类", item.standard_question, excerpt(item.answer)]
                    for item in result.items]
            text = f"共 {result.total} 条 · 第 {result.page} / {last} 页" if rows else "当前条件暂无结果。"
            return rows, result.page, note(text), gr.update(interactive=result.page > 1), gr.update(interactive=result.page < last)

        def load_catalog():
            try:
                overview = api.overview()
            except FAQApiError as error:
                return note(str(error)), "", gr.update()
            if overview.faq.count is None:
                return note(f"本地 FAQ 暂不可用 · {overview.faq.source.status}"), "", gr.update()
            rows = [item for item in overview.faq.categories if item.category]
            maximum = max(1, max((item.count for item in overview.faq.categories), default=0))
            bars = "".join(
                f'<li><span>{escape(item.category or "未分类")}</span>'
                f'<span class="catalog-track" aria-hidden="true"><span style="width:{item.count / maximum:.2%}"></span></span>'
                f'<strong>{item.count}</strong></li>'
                for item in overview.faq.categories
            )
            chart = f'<div class="catalog-plot"><h3>FAQ 分类分布</h3><ol aria-label="各分类的 FAQ 条数">{bars}</ol></div>'
            values = [("中文 FAQ", overview.faq.count), ("保险类别", len(rows)),
                      ("必填字段为空", quality.get("empty")), ("重复问答", quality.get("duplicates"))]
            stats = "".join(stat(label, str(value) if value is not None else "暂无记录") for label, value in values)
            return ('<div class="training-stat-grid">' + stats + "</div>", chart,
                    gr.update(choices=[("全部类别", ""), *(item.category for item in rows)], value=""))

        def show_record(event: gr.SelectData):
            values = event.row_value
            if not values:
                return note("请选择一条 FAQ。")
            try:
                item = api.get_faq(str(values[0]))
            except FAQApiError as error:
                return note(str(error))
            return f"""<article class="training-record">
                <span class="faq-id">{escape(item.faq_id)}</span>
                <h3>{escape(item.standard_question)}</h3><p>{escape(item.answer)}</p>
            </article>"""

        targets = [browser, page, pager, prev, next_page]
        demo.load(load_catalog, outputs=[catalog_stats, categories, category], api_visibility="private")
        demo.load(lambda: fetch("", "", 1), outputs=targets, api_visibility="private")
        gr.on([submit.click, keyword.submit, category.input],
              lambda text, selected: (*fetch(text, selected, 1), (text, selected)),
              [keyword, category], [*targets, filters], api_visibility="private")
        prev.click(lambda selected, number: fetch(*selected, number - 1), [filters, page], targets, api_visibility="private")
        next_page.click(lambda selected, number: fetch(*selected, number + 1), [filters, page], targets, api_visibility="private")
        browser.select(show_record, outputs=detail, api_visibility="private")

    build_split_workspace(data, api)
    build_augmentation_workspace(api)
    build_import_workspace(api, "quora")
