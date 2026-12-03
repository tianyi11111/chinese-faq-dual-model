"""Five-module local Gradio workspace backed by the FAQ management API."""

from html import escape
from pathlib import PurePosixPath

import gradio as gr

from backend.management_schemas import ModelEvaluation, ModelInfo
from faq_api import FAQApiClient, FAQApiError
from platform_data import build_data_workspace
from training_data import MODELS, TrainingArtifacts
from training_page import build_training_tab, format_number, note, percent, section, stat, table


PAGES = {
    "data": ("/", "数据管理", "导入本机文件、检查数据质量并浏览中文保险知识库"),
    "configuration": ("/configuration", "模型配置", "核对两路 Siamese 模型和当前语义匹配方案"),
    "training": ("/training", "训练管理", "查看训练曲线、实验参数与真实评估结果"),
    "models": ("/models", "模型管理", "查看已归档的权重文件及当前加载状态"),
    "ask": ("/ask", "智能问答", "检索标准答案，并回看本机查询历史"),
}
STEPS = (
    ("数据导入", "CSV 预览", "data", "/#import-preview"),
    ("清洗划分", "质量与分类", "data", "/#catalog-distribution"),
    ("模型配置", "编码器与召回", "configuration", "/configuration"),
    ("训练管理", "参数与曲线", "training", "/training"),
    ("模型评估", "分类与检索", "training", "/training#classification-evaluation"),
    ("模型归档", "权重与状态", "models", "/models"),
    ("智能问答", "提问与回看", "ask", "/ask"),
)
SECTION_LINKS = {
    "data": (("导入预览", "import-preview"), ("分类统计", "catalog-distribution"),
             ("FAQ 表格", "catalog-browser"), ("数据划分", "split-plan")),
    "training": (("参数草案", "parameter-draft"), ("本地训练", "local-experiments"), ("训练曲线", "training-curves"),
                 ("模型评估", "classification-evaluation")),
    "ask": (("提问", "dashboard-search"), ("推荐与模型", "dashboard-results"),
            ("融合排序", "dashboard-fusion"), ("查询历史", "query-history")),
}
DECISIONS = {"answer": "直接推荐", "choose": "待选择", "clarify": "待澄清", "no_candidates": "无候选"}
HISTORY_PAGE_SIZE = 8

FLOW_NAVIGATION = """
const syncStep = () => {
    if (!element.isConnected) {
        window.removeEventListener("hashchange", syncStep);
        return;
    }
    const steps = [...element.querySelectorAll(".platform-flow a")];
    const active = steps.find(link =>
        link.pathname === location.pathname && link.hash && link.hash === location.hash
    ) || steps.find(link => link.hasAttribute("data-page-step"));
    for (const link of steps) {
        if (link === active) link.setAttribute("aria-current", "step");
        else link.removeAttribute("aria-current");
    }
    const target = document.getElementById(location.hash.slice(1));
    if (target && target.closest(".platform-main") === element.closest(".platform-main")) {
        requestAnimationFrame(() => target.scrollIntoView({block: "start"}));
    }
};
window.addEventListener("hashchange", syncStep);
syncStep();
if (location.hash) setTimeout(syncStep, 150);
"""


def sidebar(active: str) -> str:
    links = "".join(
        f'<a href="{path}" {"aria-current=page" if key == active else ""}>{label}</a>'
        for key, (path, label, _) in PAGES.items()
    )
    return f"""
        <div class="platform-brand">
            <span class="brand-icon" aria-hidden="true"></span>
            <div><strong>中文 FAQ</strong><span>智能问答平台</span></div>
        </div>
        <details class="platform-menu" open>
            <summary>模块导航</summary>
            <nav aria-label="模块导航">{links}</nav>
        </details>
    """


def platform_header(active: str) -> str:
    _, label, description = PAGES[active]
    primary_step = next(step[0] for step in STEPS if step[2] == active)
    steps = "".join(
        f'<li><a href="{target}" {"aria-current=step data-page-step" if name == primary_step else ""}>'
        f'<span class="flow-number">{index:02d}</span>'
        f'<span class="flow-label"><strong>{name}</strong><span>{detail}</span></span></a></li>'
        for index, (name, detail, _, target) in enumerate(STEPS, 1)
    )
    section_links = SECTION_LINKS.get(active)
    jump = ""
    if section_links:
        destinations = "".join(f'<a href="#{anchor}">{name}</a>' for name, anchor in section_links)
        jump = f'<nav class="platform-jump" aria-label="本页导航">{destinations}</nav>'
    return f"""
        <header class="platform-header">
            <h1>{label}</h1><p>{description}。</p>
            <nav class="platform-flow" aria-label="业务流程"><ol>{steps}</ol></nav>
            {jump}
        </header>
    """


def model_status(model: ModelInfo) -> str:
    return "已加载" if model.status == "loaded" else "暂不可用"


def format_time(value) -> str:
    return value.astimezone().strftime("%Y-%m-%d %H:%M:%S") if value else "暂无记录"


def model_configuration(model: ModelInfo) -> str:
    title = f'<article class="architecture" data-model="{escape(model.model_id)}"><h3>{escape(model.name)}</h3>'
    if model.architecture is None or model.encoding is None:
        return title + note(f"运行状态 · {model_status(model)}") + "</article>"
    encoding = model.encoding
    architecture = model.architecture
    direction = "双向" if architecture.bidirectional else "单向"
    name = model.name.removeprefix("Siamese ")
    return title + f"""
        <div class="architecture-input"><span>用户问题</span><span>候选标准答案</span></div>
        <div class="architecture-stage"><strong>共享词嵌入</strong><span>{encoding.vocab_size:,} 词 · {encoding.embedding_dim} 维</span></div>
        <div class="architecture-stage"><strong>共享{direction} {escape(name)}</strong><span>{architecture.recurrent_layers} 层 · 每方向 {architecture.hidden_dim} 维</span></div>
        <div class="architecture-stage"><strong>末层特征提取</strong><span>拼接前向与后向的末端隐藏状态</span></div>
        <div class="architecture-stage"><strong>全连接分类头</strong><span>配对拼接、绝对差、逐元素乘积 · {architecture.hidden_dim * 8} → 128 → 1</span></div>
        <div class="architecture-stage"><strong>匹配分数</strong><span>单个 logit，经 sigmoid 转为排序分数</span></div>
        <div class="architecture-facts">
            {stat("运行设备", (model.device or "暂无记录").upper())}
            {stat("参数量", format_number(model.parameter_count))}
            {stat("权重大小", format_number(model.checkpoint.size_bytes / (1024**2), ".2f") + " MiB" if model.checkpoint.size_bytes is not None else "暂无记录")}
            {stat("最大序列长度", str(encoding.max_len))}
            {stat("权重状态", model_status(model))}
        </div>
    </article>"""


def build_configuration(api: FAQApiClient, demo: gr.Blocks) -> None:
    with gr.Column(elem_classes=["training-surface"]):
        gr.HTML(section("语义匹配方案"), padding=False)
        gr.HTML("""
            <ol class="platform-pipeline">
                <li><strong>用户问题</strong><span>自然语言输入</span></li>
                <li><strong>TF-IDF 召回</strong><span>检索知识库候选</span></li>
                <li><strong>双模型打分</strong><span>问题与候选标准答案配对</span></li>
                <li><strong>RRF 融合</strong><span>结合各路排名给出推荐</span></li>
            </ol>
        """, padding=False)
        gr.HTML('<a class="platform-link" href="/training#parameter-draft">打开实验参数草案</a>', padding=False)
    with gr.Column(elem_classes=["training-surface"]):
        gr.HTML(section("已加载的模型结构", "以下配置来自当前 FastAPI 进程。"), padding=False)
        selection = gr.Radio([("双模型对比", "both"), ("BiLSTM", "bilstm"), ("BiGRU", "bigru")],
                             value="both", label="查看模型", show_label=False, elem_id="platform-model-toggle")
        diagram = gr.HTML(note("正在读取本机模型…"), padding=False, elem_id="platform-model-config")

        def load(key: str):
            try:
                models = api.list_models() if key == "both" else [api.get_model(key)]
            except FAQApiError as error:
                return note(str(error))
            if not models:
                return note("暂无模型记录。")
            return '<div class="architectures">' + "".join(model_configuration(model) for model in models) + "</div>"

        demo.load(lambda: load("both"), outputs=diagram, api_visibility="private")
        selection.change(load, selection, diagram, api_visibility="private")


def classification_card(evaluation: ModelEvaluation) -> str:
    title = f'<article class="platform-evaluation-card" data-model="{escape(evaluation.model_id)}"><h3>{escape(evaluation.name)}</h3>'
    metrics = evaluation.classification
    source = escape(evaluation.test_source.path)
    if metrics is None:
        return title + note(f"测试记录暂不可用 · {evaluation.test_source.status}") + "</article>"
    matrix = metrics.confusion_matrix
    labels = matrix.labels
    cells = "".join(
        f'<tr><th scope="row">{escape(label)}</th>'
        + "".join(f'<td class="{"correct" if index == column else ""}">{count}</td>'
                  for column, count in enumerate(row)) + "</tr>"
        for index, (label, row) in enumerate(zip(labels, matrix.values, strict=True))
    )
    figures = "".join(stat(key, percent(value)) for key, value in (
        ("Accuracy", metrics.accuracy), ("Precision", metrics.precision),
        ("Recall", metrics.recall), ("F1", metrics.f1),
    ))
    return title + f"""
        <div class="training-stat-grid">{figures}</div>
        <table class="platform-matrix">
            <caption>混淆矩阵 · {metrics.sample_count} 对样本</caption>
            <thead><tr><th scope="col">实际 ＼ 预测</th><th scope="col">{escape(labels[0])}</th>
                <th scope="col">{escape(labels[1])}</th></tr></thead>
            <tbody>{cells}</tbody>
        </table>
        <p class="training-note">{source}</p>
    </article>"""


def build_evaluation(api: FAQApiClient, demo: gr.Blocks) -> None:
    with gr.Column(elem_id="classification-evaluation", elem_classes=["training-surface"]):
        gr.HTML(section("模型评估", "分类测试衡量问题–答案配对，检索评估衡量系统找回目标 FAQ 的效果。"), padding=False)
        classification = gr.HTML(note("正在读取原始分类测试…"), padding=False, elem_id="platform-classification")
        gr.HTML(section("FAQ 检索评估"), padding=False)
        scope = gr.HTML(note("正在读取检索实验…"), padding=False, elem_id="platform-benchmark-scope")
        records = table(["检索策略", "Recall@1", "Recall@5", "MRR"], [], "platform-benchmark-table",
                        widths=[170, 140, 140, 125], pinned=1)

        def load_classification():
            try:
                experiments = api.list_evaluations()
            except FAQApiError as error:
                return note(str(error))
            if not experiments:
                return note("暂无分类测试记录。")
            return '<div class="architectures">' + "".join(classification_card(item) for item in experiments) + "</div>"

        def load_benchmark():
            try:
                evaluation = api.retrieval_evaluation()
            except FAQApiError as error:
                return note(str(error)), []
            benchmark = evaluation.benchmark
            if benchmark is None:
                return note(f"检索评估暂不可用 · {evaluation.source.status}"), []
            rows = [[name, percent(item.recall_at_1), percent(item.recall_at_5), f"{item.mrr:.4f}"]
                    for name, item in benchmark.methods.items()]
            return note(f"归档实验 · {benchmark.queries} 个标注问题 · {evaluation.source.path}"), rows

        demo.load(load_classification, outputs=classification, api_visibility="private")
        demo.load(load_benchmark, outputs=[scope, records], api_visibility="private")


def build_model_inventory(api: FAQApiClient, demo: gr.Blocks) -> None:
    def active_rows():
        models = api.list_models()
        return [[item.model_id, item.name, PurePosixPath(item.checkpoint.path).name,
                 f"{item.checkpoint.size_bytes / 1024**2:.2f} MiB" if item.checkpoint.size_bytes is not None else "暂无记录",
                 model_status(item), (item.device or "暂无记录").upper(), format_time(item.checkpoint.modified_at)]
                for item in models]

    def version_detail(identifier, data):
        item = next((item for item in (data or {}).get("versions", []) if item["id"] == identifier), None)
        if not item:
            return note("请选择已登记的权重版本。")
        metrics = item.get("metrics")
        state = "当前推理使用" if item["active"] else "已归档"
        lines = [note(f"{item['name']} · {state} · {item['filename']}"),
                 note(f"最佳 Epoch {format_number(item.get('best_epoch'))} · 最低验证损失 "
                      f"{format_number(item.get('best_validation_loss'), '.6f')} · 训练耗时 "
                      f"{format_number(item.get('duration_seconds'), '.2f')} 秒")]
        if metrics:
            labels = ("Accuracy", "Precision", "Recall", "F1")
            values = [stat(label, percent(metrics[label.lower()])) for label in labels]
            lines.append('<div class="training-stat-grid">' + "".join(values) + "</div>")
            matrix = metrics.get("confusion_matrix")
            if isinstance(matrix, dict):
                matrix = matrix["values"]
            if matrix:
                lines.append(note(f"测试样本 {metrics['sample_count']} · 混淆矩阵 {matrix}（行真实，列预测）"))
        else:
            lines.append(note("当前版本无测试记录。"))
        return "".join(lines)

    def update(run, version, previous, message="", *, force=False):
        try:
            data = api.model_versions()
            if data == previous and not force:
                return tuple(gr.skip() for _ in range(7))
            run_choices = [(f"{MODELS[item['model']]} · {item['id'][:8]} · {item['epochs']} 轮", item["id"])
                           for item in data["completed_runs"]]
            available = [(f"{MODELS[item['model']]} · {item['name']}" + (" · 使用中" if item["active"] else ""), item["id"])
                         for item in data["versions"] if item["size_bytes"] is not None]
            run = run if run in {ident for _, ident in run_choices} else None
            allowed = {ident for _, ident in available}
            version = version if version in allowed else (available[0][1] if available else None)
            versions = [[item["id"] if item["run_id"] is None else item["id"][:8], MODELS[item["model"]],
                         item["name"], "当前使用" if item["active"] else "归档",
                         f"{item['size_bytes'] / 1024**2:.2f} MiB" if item["size_bytes"] is not None else "缺失",
                         format_number(item.get("epochs")),
                         percent(item["metrics"]["accuracy"]) if item.get("metrics") else "暂无记录"]
                        for item in data["versions"]]
            text = message or f"本地版本 {len(available)} 个 · 可登记实验 {len(run_choices)} 个。"
            return (active_rows(), versions, gr.update(choices=run_choices, value=run),
                    gr.update(choices=available, value=version), data, note(text), version_detail(version, data))
        except FAQApiError as error:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), note(str(error)), gr.skip()

    def register(run, name, current, previous):
        if not run:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), note("请选择一个已完成并评估的实验。"), gr.skip()
        try:
            added = api.register_version(run, name or "")
        except FAQApiError as error:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), note(str(error)), gr.skip()
        return update(run, added["id"], previous, "版本已登记并复制权重到本机归档。", force=True)

    def switch(run, version, previous):
        if not version:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), note("请先选择权重版本。"), gr.skip()
        try:
            selected = api.activate_version(version)
        except FAQApiError as error:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), note(str(error)), gr.skip()
        return update(run, version, previous, f"{MODELS[selected['model']]} 当前使用「{selected['name']}」。", force=True)

    def export(version):
        try:
            return (api.export_version(version), note("权重已导出，可在下方下载。")) if version else (None, note("请先选择权重版本。"))
        except FAQApiError as error:
            return None, note(str(error))

    def open_model(event: gr.SelectData):
        if not event.row_value:
            return note("请选择模型。")
        try:
            model = api.get_model(str(event.row_value[0]))
        except FAQApiError as error:
            return note(str(error))
        return (model_configuration(model) + note(f"当前权重文件 · {model.checkpoint.path}")
                + note(f"本次加载时间 · {format_time(model.loaded_at)}"))

    with gr.Column(elem_classes=["training-surface"]):
        gr.HTML(section("本地模型权重", "点击当前模型查看实际加载的结构和编码配置。"), padding=False)
        listing = table(["模型编号", "模型", "权重文件", "大小", "加载状态", "设备", "文件修改时间"], [],
                        "platform-model-inventory", widths=[100, 152, 225, 100, 98, 62, 170], pinned=1)
        detail = gr.HTML(padding=False, elem_id="platform-model-detail")
        listing.select(open_model, outputs=detail, api_visibility="private")
        gr.HTML(section("本机版本", "训练结束后，可登记其最佳权重。显式切换后，智能问答使用所选版本。"), padding=False)
        version_rows = table(["版本号", "模型", "名称", "状态", "权重大小", "训练轮数", "测试 Accuracy"], [],
                             "platform-model-versions", widths=[125, 154, 180, 95, 98, 92, 138], pinned=1)
        with gr.Row(elem_classes=["platform-controls"]):
            run = gr.Dropdown([], label="已完成的实验", interactive=True)
            name = gr.Textbox(label="版本名称", placeholder="留空使用实验编号")
            register_button = gr.Button("创建版本", size="sm", variant="primary", scale=0)
        with gr.Row(elem_classes=["platform-controls"]):
            version = gr.Dropdown([], label="本机权重版本", interactive=True)
            load_button = gr.Button("加载并切换", size="sm", variant="primary", scale=0)
            export_button = gr.Button("导出权重", size="sm", scale=0)
            reload_button = gr.Button("刷新版本", size="sm", scale=0)
        status = gr.HTML(note("正在读取模型版本…"), padding=False, elem_id="model-version-status")
        metrics = gr.HTML(padding=False, elem_id="model-version-metrics")
        download = gr.File(label="已导出权重", interactive=False)
        snapshot = gr.State(None)
        clock = gr.Timer(4)
        outputs = [listing, version_rows, run, version, snapshot, status, metrics]
        inputs = [run, version, snapshot]
        demo.load(update, inputs, outputs, api_visibility="private")
        clock.tick(update, inputs, outputs, api_visibility="private", show_progress="hidden")
        reload_button.click(lambda *args: update(*args, force=True), inputs, outputs, api_visibility="private")
        register_button.click(register, [run, name, version, snapshot], outputs, api_visibility="private")
        load_button.click(switch, inputs, outputs, api_visibility="private")
        export_button.click(export, version, [download, status], api_visibility="private")
        version.input(version_detail, [version, snapshot], metrics, api_visibility="private")


def build_history(api: FAQApiClient, demo: gr.Blocks, events, render_snapshot) -> None:
    with gr.Column(elem_id="query-history", elem_classes=["training-surface"]):
        gr.HTML(section("查询历史", "点击记录回看当时的标准答案、模型结果和融合排名。"), padding=False)
        with gr.Row(elem_classes=["platform-controls"]):
            query = gr.Textbox(label="问题关键词", min_width=150, elem_id="history-keyword")
            decision = gr.Dropdown([("全部状态", ""), *((label, key) for key, label in DECISIONS.items())],
                                   value="", label="匹配状态", min_width=130, elem_id="history-decision")
            filter_button = gr.Button("筛选历史", scale=0, min_width=90)
            refresh = gr.Button("刷新历史", scale=0, min_width=90)
        history = table(["记录编号", "时间", "用户问题", "状态", "推荐 FAQ"], [],
                        "platform-history-table", widths=[98, 174, 315, 110, 115], pinned=1)
        with gr.Row(elem_classes=["platform-pager"]):
            status = gr.HTML(note("正在读取本机历史…"), padding=False, elem_id="platform-history-status")
            previous = gr.Button("上一页", size="sm", scale=0, min_width=70, interactive=False)
            following = gr.Button("下一页", size="sm", scale=0, min_width=70, interactive=False)
        snapshot = gr.HTML(padding=False, elem_id="platform-history-snapshot")
        page = gr.State(1)
        filters = gr.State(("", ""))

        def load(text, filter_key, number):
            try:
                records = api.list_history(number, HISTORY_PAGE_SIZE, text or "", filter_key or "")
            except FAQApiError as error:
                return [], number, note(str(error)), gr.update(interactive=False), gr.update(interactive=False)
            last = max(1, (records.total + records.page_size - 1) // records.page_size)
            rows = [[item.id, format_time(item.asked_at), item.question, DECISIONS[item.decision],
                     item.recommended_faq_id or "—"] for item in records.items]
            text = f"共 {records.total} 条 · 第 {number} / {last} 页" if rows else "当前条件暂无查询记录。"
            return rows, number, note(text), gr.update(interactive=number > 1), gr.update(interactive=number < last)

        def open_entry(event: gr.SelectData):
            if not event.row_value:
                return note("请选择一条查询记录。")
            try:
                result = api.get_history(int(event.row_value[0]))
            except FAQApiError as error:
                return note(str(error))
            info = note(f"记录 #{result.id} · {format_time(result.asked_at)} · {DECISIONS[result.decision]}")
            return f'<section class="platform-snapshot">{info}<h3>{escape(result.question)}</h3>{render_snapshot(result.result)}</section>'

        targets = [history, page, status, previous, following]
        demo.load(lambda: load("", "", 1), outputs=targets, api_visibility="private")
        gr.on([filter_button.click, refresh.click, decision.input, query.submit],
              lambda text, key: (*load(text, key, 1), (text, key)),
              [query, decision], [*targets, filters], api_visibility="private")
        previous.click(lambda selected, number: load(*selected, number - 1),
                       [filters, page], targets, api_visibility="private")
        following.click(lambda selected, number: load(*selected, number + 1),
                        [filters, page], targets, api_visibility="private")
        history.select(open_entry, outputs=snapshot, api_visibility="private")
        for event in events:
            event.then(lambda selected: load(*selected, 1), filters, targets, api_visibility="private")


def build_platform_page(
    key: str, api: FAQApiClient, demo: gr.Blocks, artifacts: TrainingArtifacts,
    search_workspace, render_snapshot,
) -> None:
    with gr.Row(elem_id="faq-dashboard", elem_classes=["platform-shell"]):
        with gr.Column(scale=0, min_width=0, elem_classes=["platform-sidebar"]):
            gr.HTML(sidebar(key), padding=False)
        with gr.Column(min_width=0, elem_classes=["training-main", "platform-main", f"platform-{key}"]):
            gr.HTML(platform_header(key), padding=False, js_on_load=FLOW_NAVIGATION)
            if key == "data":
                build_data_workspace(api, artifacts, demo)
            elif key == "configuration":
                build_configuration(api, demo)
            elif key == "training":
                build_training_tab(artifacts, api)
                build_evaluation(api, demo)
            elif key == "models":
                build_model_inventory(api, demo)
            else:
                events = search_workspace()
                build_history(api, demo, events, render_snapshot)
