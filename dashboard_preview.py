"""Preview the FAQ dashboard using the existing FastAPI service."""

import argparse
import os
from collections.abc import Sequence
from functools import partial
from html import escape
from pathlib import Path

import gradio as gr

from app import format_fused_top_five, format_top_five
from backend.schemas import IndependentRankings, ModelMatch, SearchResponse
from faq_api import DEFAULT_API_URL, FAQApiClient, FAQApiError
from local_runtime import LOOPBACK_HOST, configure_local_runtime, gradio_app_options
from training_data import load_training_artifacts
from platform_ui import DECISIONS, PAGES, build_platform_page

EXAMPLES = (
    ("社保缴费档次", "社保缴费档次选高的还是低的？"),
    ("生育保险", "社保里的生育保险是怎么回事？"),
    ("联合年金保险", "什么是联合年金保险？"),
)
EMPTY_ANSWER = """
    <div class="answer-empty">
        <strong>从一个问题开始</strong>
        <p>输入问题或点选上方示例，查看匹配的标准问题和答案。</p>
    </div>
"""
EMPTY_TABLE = '<p class="empty-note">搜索后显示融合排序和各模型分数。</p>'


def model_panel(name: str, description: str, matches: Sequence[ModelMatch]) -> str:
    title = f'<div class="model-name"><h3>{name}</h3><span>{description}</span></div>'
    card = f'<article class="model-card" data-model="{name.casefold()}">'
    if not matches:
        return f'{card}{title}<p class="empty-note">暂无匹配结果</p></article>'
    top = matches[0]
    rows = "".join(
        f'<li><span class="model-position">{rank:02d}</span>'
        f'<span class="model-candidate">{escape(question)} <span class="model-id">{escape(faq_id)}</span></span>'
        f'<span class="match-score">{score:.6f}</span></li>'
        for rank, faq_id, question, score in format_top_five(matches)
    )
    return f"""
        {card}
            <details>
                <summary>
                    <div class="model-heading">
                        {title}
                        <strong class="match-score" aria-label="匹配分数 {top.score:.6f}">{top.score:.6f}</strong>
                    </div>
                    <p class="model-match">{escape(top.standard_question)}</p>
                    <div class="model-meta">
                        <span class="model-id">{escape(top.faq_id)}</span>
                        <span class="model-toggle">Top-5</span>
                    </div>
                </summary>
                <ol>{rows}</ol>
            </details>
        </article>
    """


def render_models(rankings: IndependentRankings | None = None, *, include_lexical: bool = True) -> str:
    rankings = rankings or IndependentRankings(tfidf=[], bilstm=[], bigru=[])
    panels = [model_panel("TF-IDF", "文本召回", rankings.tfidf)] if include_lexical else []
    panels.extend((
        model_panel("BiLSTM", "语义重排", rankings.bilstm),
        model_panel("BiGRU", "语义重排", rankings.bigru),
    ))
    return '<div class="dashboard-model-list">' + "".join(panels) + "</div>"


def render_answer(result: SearchResponse) -> str:
    best = result.best_match
    recommendation = result.recommendation
    if recommendation is not None and result.confidence.decision == "answer":
        return f"""
            <div class="answer-lead">
                <div>
                    <div class="answer-tags"><span class="pill positive">已匹配</span>
                        <span class="faq-id">{escape(recommendation.faq_id)}</span></div>
                    <h3>{escape(recommendation.standard_question)}</h3>
                </div>
                <div class="rrf-value"><span>RRF 分数</span><strong>{recommendation.rrf_score:.6f}</strong></div>
            </div>
            <div class="answer-content"><h4>标准答案</h4><p>{escape(recommendation.answer)}</p></div>
        """
    if result.confidence.decision == "choose" and result.confidence.choice_previews:
        return """
            <div class="answer-lead">
                <div><span class="pill caution">待确认</span><h3>请选择更接近的问题</h3></div>
            </div>
        """
    if best is None:
        title = "未找到匹配的 FAQ"
        message = "请补充问题细节，或换一种说法再试。"
    else:
        title = "未找到可靠答案"
        message = "请补充险种、地区或具体情况后再试。"
    return f"""
        <div class="answer-lead">
            <div><span class="pill caution">待确认</span><h3>{title}</h3></div>
        </div>
        <div class="answer-content"><p>{message}</p></div>
    """


def render_fusion(result: SearchResponse) -> str:
    rows = []
    for row in format_fused_top_five(result):
        rank, faq_id, question, rrf, tf_rank, tf_score, lstm_rank, lstm_score, gru_rank, gru_score = row
        source_cells = "".join(
            f'<td><span class="table-rank">第 {place} 名</span>'
            f'<span class="table-score">{score:.6f}</span></td>'
            for place, score in ((tf_rank, tf_score), (lstm_rank, lstm_score), (gru_rank, gru_score))
        )
        rows.append(
            f'<tr><td><span class="fused-rank">{rank:02d}</span></td>'
            f'<td class="table-question"><span>{escape(question)}</span>'
            f'<span class="faq-id">{escape(faq_id)}</span></td>'
            f'<td class="fused-score">{rrf:.6f}</td>{source_cells}</tr>'
        )
    if not rows:
        return '<p class="empty-note">本次搜索没有可展示的候选。</p>'
    lexical = format_top_five(result.rankings.tfidf)
    recalled = "".join(f"<li>{rank}. {escape(faq_id)} · {escape(question)} · {score:.6f}</li>"
                       for rank, faq_id, question, score in lexical)
    return """
        <p class="table-scroll-hint">左右滑动查看各模型分数，排名保持在左侧。</p>
        <div class="fusion-scroll" role="region" aria-label="融合 Top-5 结果" tabindex="0">
            <table class="fusion-table" aria-label="融合 Top-5 结果">
                <thead><tr><th scope="col">排名</th><th scope="col">候选 FAQ</th><th scope="col">RRF 分数</th>
                    <th scope="col">TF-IDF</th><th scope="col">BiLSTM</th><th scope="col">BiGRU</th>
                </tr></thead><tbody>
    """ + "".join(rows) + "</tbody></table></div>" + (
        f'<details class="fusion-recall"><summary>TF-IDF 独立召回 Top-5</summary><ol>{recalled}</ol></details>'
        if lexical else ""
    )


def build_search_workspace(api: FAQApiClient, demo: gr.Blocks, *, comparison: bool = False):
    heading = "<h3>用中文问题测试双模型</h3>" if comparison else "<h1>查找 FAQ 答案</h1>"

    def search_heading(status: str) -> str:
        return f'<div class="search-heading">{heading}<p role="status">{escape(status)}</p></div>'

    def check_connection() -> str:
        try:
            health = api.health()
        except FAQApiError as error:
            return search_heading(str(error))
        if health.status != "ready":
            return search_heading("FAQ 后端尚未就绪。")
        return search_heading(f"本地 FAQ 后端已连接 · {health.faq_count} 条中文 FAQ")

    def empty_results(message: str):
        return (
            f'<p class="empty-note" role="status">{escape(message)}</p>',
            render_models(include_lexical=not comparison), EMPTY_TABLE, gr.update(choices=[], value=None, visible=False), [],
            gr.update(value="", visible=False),
        )

    def search(query: str):
        if not query or not query.strip():
            yield empty_results("请输入一个问题。")
            return
        yield empty_results("正在查询本地 FAQ…")
        try:
            result = api.search(query)
        except FAQApiError as error:
            yield empty_results(str(error))
            return

        selectable = result.confidence.selectable_faq_ids if result.confidence.decision == "choose" else []
        choices = [
            (f"{item.faq_id} · {item.standard_question}\n{item.answer_preview}", item.faq_id)
            for item in result.confidence.choice_previews if item.faq_id in selectable
        ]
        query_summary = f'<p class="query-summary">用户问题 · {escape(result.question)}</p>'
        yield (
            query_summary + render_answer(result),
            render_models(result.rankings, include_lexical=not comparison), render_fusion(result),
            gr.update(choices=choices, value=None, visible=bool(choices)),
            [faq_id for _, faq_id in choices], gr.update(value="", visible=False),
        )

    def search_example(query: str):
        for result in search(query):
            yield query, *result

    def choose_answer(faq_id: str | None, selectable: list[str]):
        if faq_id is None or faq_id not in selectable:
            return gr.update(value="", visible=False)
        try:
            item = api.get_faq(faq_id)
        except FAQApiError as error:
            return gr.update(value=f'<p role="status">{escape(str(error))}</p>', visible=True)
        return gr.update(value=f"""
            <div class="answer-content selected-answer">
                <h4>标准答案 <span class="faq-id">{escape(item.faq_id)}</span></h4>
                <strong>{escape(item.standard_question)}</strong>
                <p>{escape(item.answer)}</p>
            </div>
        """, visible=True)

    with gr.Column(elem_id="dashboard-search"):
        connection = gr.HTML(search_heading("正在检查本地 FAQ 后端…"), padding=False)
        with gr.Column(elem_id="dashboard-search-form"):
            with gr.Row(elem_id="dashboard-search-row"):
                question = gr.Textbox(
                    label="请输入您的问题", placeholder="输入你的问题…",
                    lines=1, max_lines=3, show_label=False, container=False,
                    elem_id="dashboard-question",
                )
                submit = gr.Button("开始智能匹配", variant="primary", elem_id="dashboard-submit")
            with gr.Row(elem_id="dashboard-examples"):
                gr.HTML('<span class="example-label">试一个问题</span>', padding=False)
                example_buttons = [gr.Button(label, size="sm") for label, _ in EXAMPLES]
    with gr.Row(elem_id="dashboard-results"):
        with gr.Column(scale=7, min_width=0, elem_id="dashboard-answer", elem_classes=["dashboard-panel"]):
            gr.HTML("<h2>推荐答案</h2>", padding=False)
            answer = gr.HTML(EMPTY_ANSWER, padding=False)
            candidate = gr.Radio(label="查看候选的完整答案", choices=[], visible=False,
                                 elem_id="dashboard-candidate")
            selection = gr.State([])
            chosen = gr.HTML(visible=False, padding=False)
        with gr.Column(scale=4, min_width=0, elem_id="dashboard-models", elem_classes=["dashboard-panel"]):
            gr.HTML("<h2>模型对比</h2>", padding=False)
            models = gr.HTML(render_models(include_lexical=not comparison), padding=False)
    with gr.Column(elem_id="dashboard-fusion", elem_classes=["dashboard-panel"]):
        gr.HTML("<h2>融合 Top-5</h2>", padding=False)
        fusion = gr.HTML(EMPTY_TABLE, padding=False)
    outputs = [answer, models, fusion, candidate, selection, chosen]
    input_events = dict(api_visibility="private", concurrency_id="dashboard-search")
    events = [gr.on([submit.click, question.submit], search, question, outputs,
                    show_progress="minimal", **input_events)]
    candidate.input(choose_answer, [candidate, selection], chosen, **input_events)
    for button, (_, example) in zip(example_buttons, EXAMPLES):
        events.append(button.click(partial(search_example, example), outputs=[question, *outputs],
                                   show_progress="minimal", **input_events))
    demo.load(check_connection, outputs=connection, api_visibility="private", show_progress="hidden")
    for event in events:
        event.then(check_connection, outputs=connection, api_visibility="private", show_progress="hidden")
    return events


def render_snapshot(result: SearchResponse) -> str:
    if result.recommendation is not None:
        summary = render_answer(result)
    else:
        status = DECISIONS[result.confidence.decision]
        choices = "".join(
            f"<li><strong>{escape(item.faq_id)} · {escape(item.standard_question)}</strong>"
            f"<p>{escape(item.answer_preview)}</p></li>"
            for item in result.confidence.choice_previews
        )
        details = f"<ul>{choices}</ul>" if choices else ""
        summary = f'<p class="training-note">当次状态 · {status}</p>{details}'
    return (
        summary + '<h4>各路 Top-5</h4>' + render_models(result.rankings)
        + '<h4>融合 Top-5</h4>' + render_fusion(result)
    )


def create_app(api: FAQApiClient) -> gr.Blocks:
    artifacts = load_training_artifacts()

    def page(key: str):
        build_platform_page(
            key, api, demo, artifacts, lambda: build_search_workspace(api, demo, comparison=True), render_snapshot,
        )

    with gr.Blocks(title="中文 FAQ 智能问答平台", analytics_enabled=False) as demo:
        page("data")
    for key, (path, title, _) in PAGES.items():
        if key != "data":
            with demo.route(title, path, show_in_navbar=False):
                page(key)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="启动本机 FAQ 浅色仪表盘预览")
    parser.add_argument("--port", type=int, default=7861, help="本机监听端口")
    args = parser.parse_args()
    configure_local_runtime()
    try:
        api = FAQApiClient(os.getenv("FAQ_API_BASE_URL", DEFAULT_API_URL))
    except ValueError as error:
        parser.error(f"FAQ_API_BASE_URL {error}")
    theme = gr.themes.Soft(
        primary_hue="blue", neutral_hue="slate", font=["Segoe UI", "Microsoft YaHei UI", "sans-serif"],
    ).set(
        body_text_color="#253953", body_text_color_dark="#253953",
        body_text_color_subdued="#475d79", body_text_color_subdued_dark="#475d79",
        block_label_text_color="#253953", block_label_text_color_dark="#253953",
        background_fill_primary_dark="#ffffff", background_fill_secondary_dark="#f4f7fc",
        block_background_fill_dark="#ffffff", block_border_color_dark="#d9e3f1",
        input_background_fill_dark="#ffffff", input_border_color_dark="#bfcee6",
        button_secondary_background_fill_dark="#edf3fd", button_secondary_text_color_dark="#253953",
        table_text_color="#253953", table_text_color_dark="#253953",
        table_border_color="#d5e2f4", table_border_color_dark="#d5e2f4",
        table_even_background_fill="#f4f8ff", table_even_background_fill_dark="#f4f8ff",
        table_odd_background_fill="#ffffff", table_odd_background_fill_dark="#ffffff",
        table_row_focus="#dfebff", table_row_focus_dark="#dfebff",
    )
    project = Path(__file__).resolve().parent
    css = "\n".join((project / name).read_text(encoding="utf-8")
                    for name in ("dashboard_preview.css", "training_page.css", "platform_ui.css"))
    create_app(api).launch(
        server_name=LOOPBACK_HOST, server_port=args.port, share=False, root_path="",
        theme=theme,
        css=css,
        app_kwargs=gradio_app_options(),
        head="""<style>
            gradio-app .nav-holder { display: none; }
            gradio-app .gradio-container { overflow: clip !important; }
        </style>""",
        footer_links=[],
    )


if __name__ == "__main__":
    main()
