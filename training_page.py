"""Presentation and interactions for the FAQ training workspace."""

from html import escape
from math import ceil

import gradio as gr
import pandas as pd

from backend.management_schemas import TrainingCheckpoint
from faq_api import FAQApiClient, FAQApiError
from training_data import (
    FAQ_FILENAME, MODEL_COLORS, MODELS, NOTEBOOK, SETTINGS, SPLITS,
    Experiment, TrainingArtifacts, bounded_integer, validate_training_settings,
)

PAGE_SIZE = 8
MODEL_SHORT = {"bilstm": "BiLSTM", "bigru": "BiGRU"}


def note(text: str) -> str:
    return f'<p class="training-note">{escape(text)}</p>'


def section(title: str, description: str = "") -> str:
    return f'<div class="training-section-title"><h2>{escape(title)}</h2>{note(description) if description else ""}</div>'


def format_number(value, spec: str = ",") -> str:
    return format(value, spec) if type(value) in (int, float) else "暂无记录"


def percent(value) -> str:
    return format_number(value, ".2%")


def stat(label: str, value: str) -> str:
    return f'<div class="training-stat"><strong>{escape(value)}</strong><span>{escape(label)}</span></div>'


def table(headers, value, elem_id=None, *, datatype="str", widths=None, pinned=None):
    return gr.Dataframe(
        headers=headers, value=value, datatype=datatype, interactive=False, wrap=True, max_height=420,
        column_widths=widths, pinned_columns=pinned, buttons=["fullscreen"],
        elem_id=elem_id, elem_classes=["training-table"],
    )


def build_data_tab(data: TrainingArtifacts) -> None:
    indexed = {item.faq_id: item for item in data.faqs}
    membership = data.membership

    def show_page(query: str, page: int):
        keyword = (query or "").strip().casefold()
        results = [
            item for item in data.faqs
            if not keyword or any(keyword in text.casefold() for text in (item.faq_id, item.question, item.answer))
        ]
        last = max(1, (len(results) + PAGE_SIZE - 1) // PAGE_SIZE)
        page = min(last, max(1, page))
        start = (page - 1) * PAGE_SIZE
        rows = []
        for item in results[start:start + PAGE_SIZE]:
            answer_preview = item.answer[:68] + ("…" if len(item.answer) > 68 else "")
            rows.append([item.faq_id, item.question, answer_preview, SPLITS.get(membership.get(item.faq_id), "暂无记录")])
        status = f"共 {len(results)} 条 · 第 {page} / {last} 页"
        if not data.faqs:
            status = f"FAQ 数据不可用，请检查 data/{FAQ_FILENAME}。"
        return rows, page, note(status), gr.update(interactive=page > 1), gr.update(interactive=page < last), ""

    def show_record(event: gr.SelectData):
        record = event.row_value
        item = indexed.get(str(record[0])) if isinstance(record, list) and record else None
        if item is None:
            return note("未找到该 FAQ。")
        return f"""
            <article class="training-record">
                <span class="faq-id">{escape(item.faq_id)}</span>
                <h3>{escape(item.question)}</h3><p>{escape(item.answer)}</p>
            </article>
        """

    training_split = data.splits.get("train")
    negative_examples = training_split.negative_examples if training_split else {}

    def show_augmentation(faq_id):
        entry = indexed.get(faq_id)
        if entry is None or faq_id not in negative_examples:
            return note("暂无可预览的训练配对。")
        return f"""
            <div class="training-pair">
                <article><h3>原始问答 · 正样本 1</h3>
                    <strong>{escape(entry.faq_id)} · {escape(entry.question)}</strong>
                    <p>{escape(entry.answer)}</p></article>
                <article><h3>训练配对 · 负样本 0</h3>
                    <strong>{escape(entry.faq_id)} · {escape(entry.question)}</strong>
                    <p>{escape(negative_examples[faq_id])}</p></article>
            </div>
        """

    rows, _, page_text, _, next_update, _ = show_page("", 1)
    with gr.Column(elem_classes=["training-surface"]):
        gr.HTML(section("FAQ 数据", "按编号、问题或答案关键词搜索。点击表格中的记录即可查看完整答案。"), padding=False)
        with gr.Row(elem_classes=["training-search-controls"]):
            query = gr.Textbox(label="FAQ 编号或关键词", show_label=False, placeholder="例如 FAQ-0001 或 生育保险",
                               elem_id="training-data-query", min_width=180)
            search = gr.Button("搜索数据", variant="primary", scale=0, min_width=102)
        faq_table = table(["FAQ 编号", "标准问题", "标准答案摘要", "历史划分"], rows, "training-faq-table")
        with gr.Row(elem_classes=["training-pagination"]):
            status = gr.HTML(page_text, padding=False, elem_id="training-page-status")
            previous = gr.Button("上一页", size="sm", interactive=False, scale=0, min_width=74)
            next_page = gr.Button("下一页", size="sm", interactive=next_update["interactive"], scale=0, min_width=74)
        full_answer = gr.HTML(padding=False, elem_id="training-faq-detail")
        page = gr.State(1)
        active_query = gr.State("")
        page_outputs = [faq_table, page, status, previous, next_page, full_answer]
        gr.on([search.click, query.submit], lambda text: (*show_page(text, 1), text),
              [query], [*page_outputs, active_query], api_visibility="private")
        previous.click(lambda text, current: show_page(text, current - 1), [active_query, page],
                       page_outputs, api_visibility="private")
        next_page.click(lambda text, current: show_page(text, current + 1), [active_query, page],
                        page_outputs, api_visibility="private")
        faq_table.select(show_record, outputs=full_answer, api_visibility="private")

    with gr.Accordion("数据探索", open=False, elem_classes=["training-accordion"]):
        quality = data.quality
        gr.HTML(
            '<div class="training-stat-grid">'
            + stat("FAQ 原始条数", format_number(quality.get("rows")))
            + stat("空编号／问题／答案", format_number(quality.get("empty")))
            + stat("重复问答", format_number(quality.get("duplicates")))
            + stat("重复编号", format_number(quality.get("duplicate_ids"))) + "</div>"
            + note(f"来源为 data/{FAQ_FILENAME}。长度按字符数统计。"), padding=False,
        )
        series = [("问题", [len(item.question) for item in data.faqs]),
                  ("答案", [len(item.answer) for item in data.faqs])]
        with gr.Row(elem_classes=["training-charts"]):
            for label, lengths in series:
                bins = length_bins(lengths, 20 if label == "问题" else 100)
                gr.BarPlot(pd.DataFrame(bins, columns=["字符区间起点", "FAQ 条数"]),
                           x="字符区间起点", y="FAQ 条数", title=f"{label}长度分布",
                           x_title="字符数", tooltip="all", height=205, show_label=False, min_width=0)
        total_positive = sum(split.positive_count for split in data.splits.values())
        total_negative = sum(split.negative_count for split in data.splits.values())
        total = total_positive + total_negative
        ratio = f"正样本 {total_positive:,} 对（{total_positive / total:.0%}），负样本 {total_negative:,} 对（{total_negative / total:.0%}）。" if total else "暂无配对记录。"
        gr.HTML(note(f"{ratio} 来源为已读取的 processed 下的配对 CSV。"), padding=False)

    build_split_workspace(data)

    with gr.Accordion("数据增强与配对样本", open=False, elem_classes=["training-accordion"]):
        gr.HTML(section("训练样本构造", "原 Notebook 第 5 格通过错配答案构造负样本。原训练记录暂无同义改写或口语改写策略。"), padding=False)
        ids = sorted(negative_examples)
        selected = gr.Dropdown(ids, value=ids[0] if ids else None, label="训练集 FAQ 编号",
                               interactive=bool(ids), elem_id="training-augmentation-id")
        example = gr.HTML(show_augmentation(ids[0] if ids else None), padding=False, elem_id="training-augmentation")
        selected.change(show_augmentation, selected, example, api_visibility="private")


def build_split_workspace(data: TrainingArtifacts, api: FAQApiClient | None = None, *, open_panel: bool = False) -> None:
    api = api if api is not None else FAQApiClient()

    def run_split(train, val, test, seed, *, save: bool = False):
        try:
            ratios = [bounded_integer(value, 1, 98, "集合比例") for value in (train, val, test)]
            seed = bounded_integer(seed, 0, 2**32 - 1, "随机种子")
            result = api.dataset_operation("splits", {"ratios": ratios, "seed": seed}, save=save)
        except (ValueError, FAQApiError) as error:
            return [], note(str(error)), gr.skip()
        rows = [[SPLITS[item["split"]], item["faq_count"], item["positive"], item["negative"],
                 "、".join(item["faq_ids"][:3])] for item in result["sets"]]
        message = "已保存到本机。将划分编号填入增强或训练面板。" if save else f"随机种子 {seed}。"
        return rows, note(message), result["id"] if save else gr.skip()

    with gr.Accordion("数据划分", open=open_panel, elem_id="split-plan", elem_classes=["training-accordion"]):
        seed_text = format_number(data.split_seed, "d")
        gr.HTML(section("历史划分", f"Notebook 先按 FAQ 划分，再在各集合内构造问答对。历史随机种子 {seed_text}。"), padding=False)
        original = []
        for key, label in SPLITS.items():
            split = data.splits.get(key)
            count = len(split.faq_ids) if split and data.faqs else None
            original.append([
                label, f"{count / len(data.faqs):.0%}" if count is not None else "暂无记录",
                format_number(count), format_number(split.positive_count if split else None),
                format_number(split.negative_count if split else None),
                split.path.as_posix() if split else "暂无记录",
            ])
        table(["集合", "FAQ 占比", "FAQ 条数", "正样本", "负样本", "文件"], original, "training-original-split",
              widths=[95, 104, 105, 95, 95, 225], pinned=1)
        gr.HTML(section("新数据划分", "重复问题按组分配。各集合在内部构造正负样本。"), padding=False)
        with gr.Row(elem_classes=["training-input-grid"]):
            train = gr.Number(label="训练集 %", value=80, min_width=125)
            val = gr.Number(label="验证集 %", value=10, min_width=125)
            test = gr.Number(label="测试集 %", value=10, min_width=125)
            seed = gr.Number(label="随机种子", value=data.split_seed if data.split_seed is not None else 42, min_width=125)
        with gr.Row():
            check_split = gr.Button("预览新划分", size="sm", elem_classes=["training-action"])
            save_split = gr.Button("保存划分", size="sm", variant="primary", elem_classes=["training-action"])
        preview_message = gr.HTML(padding=False, elem_id="training-split-message")
        saved_id = gr.Textbox(label="已保存划分编号", interactive=False)
        preview_results = table(["集合", "FAQ 条数", "正样本", "负样本", "编号示例"], [], "training-draft-split",
                                widths=[95, 98, 106, 106, 290], pinned=1)
        outputs = [preview_results, preview_message, saved_id]
        check_split.click(run_split, [train, val, test, seed], outputs, api_visibility="private")
        save_split.click(lambda *args: run_split(*args, save=True), [train, val, test, seed], outputs,
                         api_visibility="private")


def build_augmentation_workspace(api: FAQApiClient) -> None:
    def augment(split, count, seed, style, *, save=False):
        try:
            payload = {"split_id": split.strip() or None,
                       "count": bounded_integer(count, 1, 500, "增强条数"),
                       "seed": bounded_integer(seed, 0, 2**32 - 1, "随机种子"), "style": style}
            result = api.dataset_operation("augmentations", payload, save=save)
        except (ValueError, FAQApiError) as error:
            return [], note(str(error)), gr.skip()
        rows = [[item["faq_id"], item["method"], item["before"], item["after"], item["answer"]] for item in result["examples"]]
        text = (f"训练配对 {result['before']} → {result['after']}，计划 {result['requested']} 条，实际新增正样本 {result['added']} 条，"
                f"原负样本 {result['negative_after']} 条。" + (" 已保存到本机。" if save else ""))
        return rows, note(text), result["id"] if save else gr.skip()

    with gr.Accordion("数据增强", open=False, elem_classes=["training-accordion"]):
        gr.HTML(section("中文正样本增强", "本机规则替换可互换的问句表达和关键词，或调整语气和标点。保留 FAQ 编号和标准答案。"), padding=False)
        with gr.Row():
            split = gr.Textbox(label="已保存划分编号", placeholder="留空使用原始划分")
            count = gr.Number(label="最多新增正样本", value=10)
            seed = gr.Number(label="增强随机种子", value=42)
            style = gr.Dropdown([("混合规则", "mixed"), ("同义表达", "synonym"), ("关键词替换", "keyword"),
                                 ("语气与标点扰动", "perturb"), ("礼貌措辞", "polite")],
                                value="mixed", label="增强方式")
        with gr.Row():
            preview = gr.Button("预览增强", size="sm")
            save = gr.Button("保存增强", size="sm", variant="primary")
        status = gr.HTML(padding=False, elem_id="training-augmentation-status")
        saved = gr.Textbox(label="已保存增强编号", interactive=False)
        rows = table(["FAQ 编号", "规则", "原问题", "增强问题", "原标准答案"], [],
                     widths=[106, 104, 220, 232, 325], pinned=1)
        preview.click(augment, [split, count, seed, style], [rows, status, saved], api_visibility="private")
        save.click(lambda *args: augment(*args, save=True), [split, count, seed, style], [rows, status, saved],
                   api_visibility="private")


def length_bins(lengths: list[int], width: int) -> list[tuple[int, int]]:
    bins = {}
    for length in lengths:
        bucket = length // width * width
        bins[bucket] = bins.get(bucket, 0) + 1
    return sorted(bins.items())


def curves(experiments: list[Experiment], keys: tuple[str, ...], *, percentage: bool = False):
    points = []
    for experiment in experiments:
        for metric in keys:
            values = experiment.history.get(metric, [])
            if not any(value is not None for value in values):
                continue
            series = f"{MODEL_SHORT[experiment.key]} · {'训练' if metric.startswith('train') else '验证'}"
            for epoch, value in enumerate(values, 1):
                plotted = value * 100 if percentage and value is not None else value
                points.append([epoch, plotted, series])
    return pd.DataFrame(points, columns=["Epoch", "数值", "曲线"])


def experiment_summary(experiments: list[Experiment]) -> str:
    parts = []
    for experiment in experiments:
        high = experiment.best("val_acc")
        low = experiment.best("val_loss", lowest=True)
        best_accuracy = f"{percent(high[1])} · 第 {high[0]} 轮" if high else "暂无记录"
        best_loss = f"{low[1]:.4f} · 第 {low[0]} 轮" if low else "暂无记录"
        parts.append(f"""
            <article data-model="{experiment.key}">
                <h3>{MODELS[experiment.key]}</h3>
                {stat("历史训练轮数", format_number(experiment.epochs if experiment.history else None))}
                {stat("训练时间", "历史 JSON 未记录")}
                {stat("训练集准确率", "暂无记录" if not experiment.best("train_acc") else percent(experiment.best("train_acc")[1]))}
                {stat("最高验证准确率", best_accuracy)}
                {stat("最低验证损失", best_loss)}
            </article>
        """)
    return '<div class="training-run-summary">' + "".join(parts) + "</div>"


def checkpoint_rows(checkpoints: list[TrainingCheckpoint]) -> list[list[str]]:
    rows = []
    for item in checkpoints:
        if item.checkpoint.status == "missing":
            load_status = "权重文件缺失"
        elif item.checkpoint.status == "invalid":
            load_status = "权重文件不可读"
        elif item.load_status == "loaded":
            load_status = f"已加载（{item.device.upper()}）" if item.device else "已加载"
        else:
            load_status = "文件存在 · 后端未加载"
        high = item.best_validation_accuracy
        low = item.best_validation_loss
        metrics = item.test_metrics
        rows.append([
            item.name, item.filename, load_status, format_number(item.best_epoch),
            f"{percent(high.value)}（第 {high.epoch} 轮）" if high else "暂无记录",
            format_number(low.value if low else None, ".6f"),
            *[percent(getattr(metrics, field, None)) for field in ("accuracy", "precision", "recall", "f1")],
        ])
    return rows


RUN_STATES = {
    "preparing": "准备数据", "running": "训练中", "pausing": "正在保存后暂停",
    "paused": "已暂停", "interrupted": "上次进程已中断", "failed": "训练失败", "completed": "已完成",
    "queued": "等待前一个模型完成",
}


def build_experiment_controls(api: FAQApiClient, fields: list) -> None:
    def render(record):
        if not record:
            return note("从本机选择一个实验，或启动新实验。"), None, None, [], [], gr.update(interactive=False), gr.update(interactive=False)
        config = record["config"]
        text = (f"{MODELS[config['model']]} · {RUN_STATES[record['status']]} · Epoch {record['epoch']}/{config['epochs']} · "
                f"{config['optimizer']} · {config['device'].upper()} · 恢复 {record['resume_count']} 次 · "
                f"训练与验证耗时 {record['duration_seconds']:.2f} 秒")
        if record["error"]:
            text += f" · {record['error']}"
        accuracy, loss = [], []
        for point in record["history"]:
            for key, label in (("train", "训练"), ("validation", "验证")):
                accuracy.append([point["epoch"], point[key]["accuracy"] * 100, label])
                loss.append([point["epoch"], point[key]["loss"], label])
        result = record["test"]
        rows, matrix = [], []
        if result is not None:
            rows.append([record["best_epoch"], record["best_validation_loss"], *[
                percent(result[field]) for field in ("accuracy", "precision", "recall", "f1")
            ]])
            matrix = [[label, *counts] for label, counts in zip(("真实不匹配", "真实匹配"), result["confusion_matrix"])]
        return (note(text), pd.DataFrame(accuracy, columns=["Epoch", "数值", "集合"]) if accuracy else None,
                pd.DataFrame(loss, columns=["Epoch", "数值", "集合"]) if loss else None, rows, matrix,
                gr.update(interactive=record["status"] in {"preparing", "running"}),
                gr.update(interactive=record["can_resume"]))

    def read_run(ident):
        try:
            return render(api.training_run(ident) if ident else None)
        except FAQApiError as error:
            return (note(str(error)), *render(None)[1:])

    def choices(records):
        return [(f"{MODELS[item['config']['model']]} · {item['created_at'][:16].replace('T', ' ')} UTC · {item['id'][:8]}",
                 item["id"]) for item in records]

    def refresh(ident):
        try:
            records = api.training_runs()
            value = ident if any(item["id"] == ident for item in records) else (records[0]["id"] if records else None)
            devices = api.training_devices()
            return (gr.update(choices=choices(records), value=value),
                    gr.update(choices=[(name.upper(), name) for name in devices]),
                    *read_run(value))
        except FAQApiError as error:
            return gr.skip(), gr.skip(), note(str(error)), *render(None)[1:]

    def start(model, optimizer, dropout, seed, device, split, augmentation, *values):
        try:
            if dropout is None or not 0 <= dropout < 1:
                raise ValueError("Dropout 需要在 0（含）到 1（不含）之间。")
            shared = dict(optimizer=optimizer, dropout=dropout, seed=bounded_integer(seed, 0, 2**32 - 1, "随机种子"),
                          device=device, split_id=split.strip() or None, augmentation_id=augmentation.strip() or None)
            configs = []
            for key in MODELS if model == "both" else (model,):
                offset = list(MODELS).index(key) * 3
                settings = validate_training_settings(*values[offset:offset + 3])
                configs.append(dict(settings, model=key, **shared))
            record = api.start_training_batch(configs)[0] if model == "both" else api.start_training(configs[0])
            return refresh(record["id"])
        except (FAQApiError, ValueError) as error:
            return gr.skip(), gr.skip(), note(str(error)), *[gr.skip() for _ in range(6)]

    def change(ident, action):
        try:
            if not ident:
                raise ValueError("请先选择实验。")
            return render(api.training_action(ident, action))
        except (FAQApiError, ValueError) as error:
            return note(str(error)), *[gr.skip() for _ in range(6)]

    def compare_runs():
        try:
            by_data = {}
            for item in api.training_runs():
                if item["status"] == "completed":
                    group = by_data.setdefault(item["inputs_sha256"], {})
                    group.setdefault(item["config"]["model"], item)
            matched = next((group for group in by_data.values() if len(group) == 2), None)
            if matched is None:
                return [], note("完成同一数据划分和编码配置的两个模型实验后，可比较测试结果。")
            rows = []
            for key in MODELS:
                item = matched[key]
                last = item["history"][-1]
                rows.append([MODELS[key], item["id"][:8], item["epoch"], f"{item['duration_seconds']:.2f}",
                             percent(last["train"]["accuracy"]),
                             percent(max(point["validation"]["accuracy"] for point in item["history"])),
                             f"{item['best_validation_loss']:.6f}", percent(item["test"]["accuracy"]), percent(item["test"]["f1"])])
            return rows, note("最新可比较的两条实验使用相同配对数据和编码。训练准确率为最后完成轮次。")
        except FAQApiError as error:
            return [], note(str(error))

    with gr.Accordion("本地训练与断点续训", open=False, elem_id="local-experiments",
                      elem_classes=["training-accordion"]) as workspace:
        gr.HTML(section("运行独立实验", "学习率、批大小和轮数来自上方参数草案。暂停在当前轮结束后生效。"), padding=False)
        with gr.Row(elem_classes=["training-input-grid"]):
            model = gr.Dropdown([*((name, key) for key, name in MODELS.items()), ("双模型依次训练", "both")],
                                value="bilstm", label="训练模型")
            optimizer = gr.Dropdown(["AdamW", "Adam", "SGD"], value="AdamW", label="优化器")
            dropout = gr.Number(label="Dropout", value=0.3)
            seed = gr.Number(label="训练随机种子", value=42)
            device = gr.Dropdown([("CPU", "cpu")], value="cpu", label="训练设备")
        with gr.Row():
            split = gr.Textbox(label="划分编号", placeholder="留空使用原始划分")
            augmentation = gr.Textbox(label="增强编号", placeholder="留空使用原训练对")
        start_button = gr.Button("启动训练", size="sm", variant="primary")
        with gr.Row():
            saved_run = gr.Dropdown([], label="本地实验", interactive=True)
            refresh_button = gr.Button("读取本机实验", size="sm")
            pause = gr.Button("保存检查点并暂停", size="sm", interactive=False)
            resume = gr.Button("从检查点续训", size="sm", interactive=False)
        status = gr.HTML(note("从本机选择一个实验，或启动新实验。"), padding=False, elem_id="course-run-status")
        with gr.Row(elem_classes=["training-charts"]):
            accuracy = gr.LinePlot(x="Epoch", y="数值", color="集合", y_lim=[0, 100],
                                   title="训练与验证准确率（%）", height=235, tooltip="all")
            loss = gr.LinePlot(x="Epoch", y="数值", color="集合", title="训练与验证损失", height=235, tooltip="all")
        test = table(["最佳 Epoch", "最佳验证损失", "测试 Accuracy", "Precision", "Recall", "F1"], [],
                     "course-run-test", widths=[106, 138, 120, 94, 87, 80], pinned=1)
        matrix = table(["真实标签", "预测不匹配", "预测匹配"], [], widths=[138, 120, 120], pinned=1)
        compare = gr.Button("比较同一数据上的双模型实验", size="sm")
        comparison_status = gr.HTML(padding=False)
        comparison = table(["模型", "实验编号", "轮数", "耗时（秒）", "训练 Acc", "最高验证 Acc",
                            "最低验证损失", "测试 Acc", "测试 F1"], [], widths=[144, 95, 70, 110, 105, 145, 135, 104, 105], pinned=1)
        timer = gr.Timer(1.5)
        outputs = [status, accuracy, loss, test, matrix, pause, resume]
        listing = [saved_run, device, *outputs]
        workspace.expand(refresh, saved_run, listing, api_visibility="private")
        refresh_button.click(refresh, saved_run, listing, api_visibility="private")
        start_button.click(start, [model, optimizer, dropout, seed, device, split, augmentation, *fields], listing,
                           api_visibility="private")
        saved_run.input(read_run, saved_run, outputs, api_visibility="private")
        def poll(ident):
            return read_run(ident) if ident else tuple(gr.skip() for _ in outputs)
        timer.tick(poll, saved_run, outputs, api_visibility="private", show_progress="hidden")
        pause.click(lambda ident: change(ident, "pause"), saved_run, outputs, api_visibility="private")
        resume.click(lambda ident: change(ident, "resume"), saved_run, outputs, api_visibility="private")
        compare.click(compare_runs, outputs=[comparison, comparison_status], api_visibility="private")


def build_training_tab(data: TrainingArtifacts, api: FAQApiClient | None = None) -> None:
    api = api if api is not None else FAQApiClient()
    experiments = list(data.experiments.values())
    accuracy_keys = ("train_acc", "val_acc")
    loss_keys = ("train_loss", "val_loss")
    colors = {
        "BiLSTM · 验证": MODEL_COLORS["bilstm"], "BiLSTM · 训练": "#5488d9",
        "BiGRU · 验证": MODEL_COLORS["bigru"], "BiGRU · 训练": "#8396af",
    }
    end = max(2, *(experiment.epochs for experiment in experiments))
    accuracy_chart = curves(experiments, accuracy_keys, percentage=True)
    loss_chart = curves(experiments, loss_keys)
    max_loss = max((value for experiment in experiments for key in loss_keys
                    for value in experiment.history.get(key, []) if value is not None), default=1)
    loss_limits = [0, max(.1, ceil(max_loss * 10) / 10)]
    with gr.Column(elem_id="training-curves", elem_classes=["training-surface"]):
        gr.HTML(section("训练曲线", "准确率衡量问题–答案配对的二分类结果。可在同一坐标尺度下对照两组实验。"), padding=False)
        selection = gr.Radio([("双模型对比", "both"), *((label, key) for key, label in MODELS.items())],
                             value="both", label="查看记录", show_label=False, elem_id="training-model-selection")
        summary = gr.HTML(experiment_summary(experiments), padding=False, elem_id="training-run-summary")
        def accuracy_status(selected):
            missing = [MODEL_SHORT[item.key] for item in selected if not item.best("train_acc")]
            details = f"{'、'.join(missing)} 的历史 JSON 未记录训练集准确率。" if missing else ""
            sources = "、".join(item.history_path.name for item in selected)
            return note(f"{details} 曲线来源为 {sources}。")

        chart_note = gr.HTML(accuracy_status(experiments), padding=False)
        with gr.Row(elem_classes=["training-charts"]):
            acc_plot = gr.LinePlot(accuracy_chart, x="Epoch", y="数值", color="曲线", color_map=colors,
                                   title="分类准确率", y_title="Accuracy（%）", x_lim=[1, end], y_lim=[0, 100],
                                   tooltip="all", height=250, show_label=False, min_width=0, elem_id="training-accuracy-plot")
            loss_plot = gr.LinePlot(loss_chart, x="Epoch", y="数值", color="曲线", color_map=colors,
                                    title="损失", y_title="Loss", x_lim=[1, end], y_lim=loss_limits, tooltip="all", height=250,
                                    show_label=False, min_width=0, elem_id="training-loss-plot")

        def update(key):
            items = [data.experiments[key]] if key in data.experiments else experiments
            return (experiment_summary(items), accuracy_status(items),
                    curves(items, accuracy_keys, percentage=True), curves(items, loss_keys))

        selection.change(update, selection, [summary, chart_note, acc_plot, loss_plot], api_visibility="private")

    with gr.Accordion("参数草案", open=False, elem_id="parameter-draft", elem_classes=["training-accordion"]):
        gr.HTML(section("配置训练参数", "起始值来自 Notebook 第 9、12、21 格。草案保存在当前浏览器。"), padding=False)
        cached = gr.BrowserState({}, storage_key="faq-training-parameters-v1", secret="faq-local-parameter-drafts-v1")
        fields = []
        with gr.Row(elem_classes=["training-parameter-grid"]):
            for key, experiment in data.experiments.items():
                setting = experiment.settings
                base = [str(setting["learning_rate"]) if setting.get("learning_rate") is not None else "",
                        setting.get("batch_size"), setting.get("epochs")]
                with gr.Column(min_width=0, elem_classes=["training-parameter-model", f"model-{key}"]):
                    gr.HTML(f"<h3>{MODELS[key]}</h3>", padding=False)
                    history = " · ".join(
                        f"{label} {setting.get(field) if setting.get(field) is not None else '暂无记录'}"
                        for field, label in SETTINGS.items()
                    )
                    gr.HTML(note(f"原训练配置　{history}"), padding=False)
                    fields.extend([
                        gr.Textbox(label="学习率", value=base[0], placeholder="例如 1e-3",
                                   elem_id=f"training-{key}-learning-rate"),
                        gr.Number(label="批大小", value=base[1]),
                        gr.Number(label="计划轮数", value=base[2]),
                    ])
        save = gr.Button("保存参数草案", variant="primary", size="sm", elem_classes=["training-action"])
        state_message = gr.HTML(note("暂无已保存草案。"), padding=False, elem_id="training-parameter-status")

        def save_drafts(*values):
            drafts = {}
            for index, (key, label) in enumerate(MODELS.items()):
                try:
                    drafts[key] = validate_training_settings(*values[index * 3:index * 3 + 3])
                except ValueError as error:
                    return gr.skip(), note(f"{label} · {error}")
            return drafts, note("已将两个模型的参数草案保存在当前浏览器。")

        def restore(drafts):
            values = []
            restored = False
            for key in MODELS:
                item = drafts.get(key) if isinstance(drafts, dict) else None
                if isinstance(item, dict) and all(field in item for field in SETTINGS):
                    values.extend(item[field] for field in SETTINGS)
                    restored = True
                else:
                    values.extend(gr.skip() for _ in SETTINGS)
            return *values, (note("已读取浏览器中的参数草案。") if restored else gr.skip())

        save.click(save_drafts, fields, [cached, state_message], api_visibility="private")
        cached.change(restore, cached, [*fields, state_message], api_visibility="private")

    build_experiment_controls(api, fields)

    def load_checkpoints():
        try:
            checkpoints = api.list_training_checkpoints()
        except FAQApiError as error:
            return [], note(str(error))
        if not checkpoints:
            return [], note("本地后端暂无检查点记录。")
        missing_sources = [
            f"{source.path}（{'缺失' if source.status == 'missing' else '读取失败'}）"
            for item in checkpoints for source in (item.history_source, item.test_source)
            if source.status != "present"
        ]
        status = note("资料不可用 · " + "、".join(missing_sources)) if missing_sources else ""
        return checkpoint_rows(checkpoints), status

    with gr.Accordion("检查点与断点续训", open=False, elem_classes=["training-accordion"]) as checkpoint_panel:
        gr.HTML(section("检查点状态", "最佳 Epoch 按最低验证损失选取。测试指标来自本地问答配对分类记录。"), padding=False)
        status = gr.HTML(note("正在读取本地后端检查点…"), padding=False)
        checkpoints = table(
            ["模型", "权重文件", "加载状态", "最佳 Epoch", "最高验证准确率", "最低验证损失",
             "Accuracy", "Precision", "Recall", "F1"],
            [], "training-checkpoints", widths=[140, 206, 114, 105, 136, 126, 89, 90, 75, 70], pinned=1,
        )
        gr.HTML(note("此表为原推理权重。完整检查点与续训操作位于上方本地训练面板。"), padding=False)
        checkpoint_panel.expand(load_checkpoints, outputs=[checkpoints, status], api_visibility="private")


def architecture(experiment: Experiment, max_len: int | None) -> str:
    meta = experiment.checkpoint
    model = MODELS[experiment.key]
    title = f'<article class="architecture" data-model="{experiment.key}"><h3>{model}</h3>'
    if not meta:
        return title + note("检查点不可用，暂无可核对的结构维度。") + "</article>"
    encoder = MODEL_SHORT[experiment.key]
    hidden = format_number(meta["hidden"])
    directions = "双向" if meta["directions"] == 2 else "单向"
    classifier = meta.get("classifier")
    features = f"{classifier[1]:,} → {classifier[0]:,} → 1" if classifier else "暂无记录"
    return title + f"""
        <div class="architecture-input"><span>问题</span><span>候选答案</span></div>
        <div class="architecture-stage"><strong>共享词嵌入</strong><span>{format_number(meta['vocabulary'])} 词 · {format_number(meta['embedding'])} 维</span></div>
        <div class="architecture-stage"><strong>共享{directions} {encoder}</strong><span>{format_number(meta['layers'])} 层 · 每方向 {hidden} 维</span></div>
        <div class="architecture-stage"><strong>拼接 q、a、|q−a|、q⊙a</strong><span>分类头 {features} · 匹配输出</span></div>
        <div class="architecture-facts">
            {stat('参数量', format_number(meta['params']))}
            {stat('最大输入长度', format_number(max_len))}
        </div>
        {note(f"结构来自 models.py 与 {experiment.checkpoint_path.name}。")}
    </article>
    """


def build_comparison_tab(data: TrainingArtifacts, inference_workspace) -> None:
    keys = list(MODELS)
    choices = [(f"{model} · 原始训练", key) for key, model in MODELS.items()]

    def compare(left: str, right: str):
        if left == right or left not in data.experiments or right not in data.experiments:
            return note("请选择两条不同的真实实验记录。"), []
        experiments = [data.experiments[key] for key in (left, right)]
        diagram = '<div class="architectures">' + "".join(architecture(item, data.max_len) for item in experiments) + "</div>"
        lines = []
        for item in experiments:
            val_best = item.best("val_acc")
            lines.append([
                f'<span class="training-model-label" data-model="{item.key}">{MODELS[item.key]}</span>',
                format_number(item.settings.get("learning_rate"), ".5g"),
                format_number(item.epochs if item.history else None),
                percent(val_best[1]) if val_best else "暂无记录",
                percent(item.test.get("accuracy")), percent(item.test.get("precision")),
                percent(item.test.get("recall")), percent(item.test.get("f1")),
                item.test_path.name if item.test else "暂无记录",
            ])
        return diagram, lines

    diagram, metrics = compare(*keys)
    with gr.Column(elem_classes=["training-surface"]):
        gr.HTML(section("双模型结构与实验对比", "查看原始模型的共享编码结构、训练配置和测试集分类指标。"), padding=False)
        with gr.Row(elem_classes=["training-comparison-controls"]):
            left = gr.Dropdown(choices, value=keys[0], label="左侧实验", min_width=150, elem_id="training-experiment-left")
            right = gr.Dropdown(choices, value=keys[1], label="右侧实验", min_width=150, elem_id="training-experiment-right")
        structures = gr.HTML(diagram, padding=False, elem_id="training-architectures")
        results = table(["实验", "学习率", "实际轮数", "最高验证 Accuracy", "测试 Accuracy",
                         "测试 Precision", "测试 Recall", "测试 F1", "测试来源"], metrics, "training-test-metrics",
                        datatype=["html"] + ["str"] * 8)
        gr.on([left.change, right.change], compare, [left, right], [structures, results], api_visibility="private")

    gr.HTML(section("推理演示", "输入中文问题，对照两种模型的匹配结果和融合推荐。"), padding=False)
    inference_workspace()


def build_training_page(data: TrainingArtifacts, inference_workspace) -> None:
    positive_negative = sum(split.positive_count + split.negative_count for split in data.splits.values())
    count = sum(bool(item.history) for item in data.experiments.values())
    gr.HTML(f"""
        <div class="training-intro">
            <div><h1>训练与模型对比</h1><p>中文 FAQ 双模型的训练资料、结构和推理演示</p></div>
            <div class="training-stat-grid">
                {stat('中文 FAQ', format_number(len(data.faqs) if data.faqs else None))}
                {stat('问答配对', format_number(positive_negative if data.splits else None))}
                {stat('训练记录', format_number(count))}
            </div>
        </div>
    """, padding=False)
    if data.errors:
        items = "".join(f"<li>{escape(error)}</li>" for error in dict.fromkeys(data.errors))
        gr.HTML(f'<div class="training-notice" role="status"><strong>资料读取状态</strong><ul>{items}</ul></div>', padding=False)
    with gr.Tabs(elem_id="training-tabs"):
        with gr.Tab("数据工作台", id="data", elem_id="training-data-tab"):
            build_data_tab(data)
        with gr.Tab("训练记录", id="runs", elem_id="training-runs-tab"):
            build_training_tab(data)
        with gr.Tab("模型对比", id="comparison", elem_id="training-comparison-tab"):
            build_comparison_tab(data, inference_workspace)
