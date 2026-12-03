"""Existing Gradio interface backed by the local FastAPI FAQ service."""

import argparse
import os
from collections.abc import Sequence
from html import escape

import gradio as gr

from backend.schemas import FAQReference, ModelMatch, SearchResponse
from faq_api import DEFAULT_API_URL, FAQApiClient, FAQApiError
from local_runtime import LOOPBACK_HOST, configure_local_runtime, gradio_app_options

TOP_FIVE_HEADERS = ["排名", "FAQ编号", "标准问题", "匹配分数"]
FUSED_HEADERS = [
    "融合排名", "FAQ编号", "标准问题", "RRF 分数",
    "TF-IDF 排名", "TF-IDF 分数", "BiLSTM 排名", "BiLSTM 分数", "BiGRU 排名", "BiGRU 分数",
]


def dark_theme() -> gr.themes.Default:
    theme = gr.themes.Default(primary_hue="orange")
    styles = vars(theme)
    return theme.set(**{
        key.removesuffix("_dark"): value
        for key, value in styles.items()
        if key.endswith("_dark") and key.removesuffix("_dark") in styles and value is not None
    })


def format_match(match: FAQReference, score: float, score_label: str) -> str:
    return (
        f"**FAQ编号**  {escape(match.faq_id)}\n\n"
        f"**标准问题**  {escape(match.standard_question)}\n\n"
        f"**{score_label}**  {score:.4f}"
    )


def format_model(name: str, matches: Sequence[ModelMatch]) -> str:
    if not matches:
        return f"## {name}\n\n没有可重排的候选。"
    best = matches[0]
    return f"## {name}\n\n{format_match(best, best.score, '匹配分数')}"


def format_fusion(result: SearchResponse) -> str:
    title = "## 融合排序结果"
    best = result.best_match
    if best is None:
        return f"{title}\n\n**需要进一步确认。** 请补充与社保或保险有关的具体问题。"

    summary = f"{title}\n\n{format_match(best, best.rrf_score, 'RRF 分数')}"
    if result.confidence.choice_previews:
        previews = [
            f"- **{escape(item.faq_id)}** {escape(item.standard_question)}"
            f"\n  {escape(item.answer_preview)}"
            for item in result.confidence.choice_previews
        ]
        return (
            f"{summary}\n\n**前几名分数接近。** 请从候选中选择要查看的标准答案。"
            f"\n\n" + "\n".join(previews)
        )
    if result.recommendation is None:
        return f"{summary}\n\n**需要进一步确认。** 请核对候选问题，或补充相关险种、地区和适用情况。"
    return f"{summary}\n\n**标准答案**\n\n{escape(result.recommendation.answer)}"


def format_top_five(matches: Sequence[ModelMatch]) -> list[list[str | int | float]]:
    return [
        [rank, match.faq_id, match.standard_question, round(match.score, 6)]
        for rank, match in enumerate(matches, 1)
    ]


def format_fused_top_five(result: SearchResponse) -> list[list[str | int | float]]:
    rows: list[list[str | int | float]] = []
    for rank, match in enumerate(result.top5, 1):
        row: list[str | int | float] = [
            rank, match.faq_id, match.standard_question, round(match.rrf_score, 6),
        ]
        sources = match.source_rankings
        for position in (sources.tfidf, sources.bilstm, sources.bigru):
            row.extend([position.rank, round(position.score, 6)])
        rows.append(row)
    return rows


def empty_results(message: str):
    return (
        message, [], [], [], [],
        gr.update(choices=[], value=None, visible=False), {},
        gr.update(value="", visible=False),
    )


def create_app(api: FAQApiClient) -> gr.Blocks:
    def faq_demo(query: str):
        if not query or not query.strip():
            return empty_results("请输入一个问题。")

        try:
            result = api.search(query)
        except FAQApiError as error:
            return empty_results(escape(str(error)))

        summary = "\n\n---\n\n".join([
            f"## 用户问题\n\n{escape(result.question.strip())}",
            format_fusion(result),
            format_model("Siamese BiLSTM", result.rankings.bilstm),
            format_model("Siamese BiGRU", result.rankings.bigru),
        ])
        selectable = {item.faq_id: item.standard_question for item in result.confidence.choice_previews}
        choices = [(f"{faq_id} · {standard_question}", faq_id)
                   for faq_id, standard_question in selectable.items()]
        return (
            summary, format_fused_top_five(result),
            format_top_five(result.rankings.bilstm), format_top_five(result.rankings.bigru),
            format_top_five(result.rankings.tfidf),
            gr.update(choices=choices, value=None, visible=bool(choices)), selectable,
            gr.update(value="", visible=False),
        )

    def show_chosen_answer(faq_id: str | None, selectable: dict[str, str]):
        if faq_id is None or faq_id not in selectable:
            return gr.update(value="", visible=False)
        try:
            entry = api.get_faq(faq_id)
        except FAQApiError as error:
            return gr.update(value=escape(str(error)), visible=True)
        return gr.update(
            value=f"## 选择的标准答案\n\n**{escape(entry.faq_id)} · "
                  f"{escape(entry.standard_question)}**\n\n{escape(entry.answer)}",
            visible=True,
        )

    with gr.Blocks(title="FAQ智能问答匹配系统", analytics_enabled=False) as demo:
        gr.Markdown(
            "# FAQ 智能问答匹配系统\n\n"
            "### 基于 Siamese BiLSTM 与 Siamese BiGRU 的中文 FAQ 匹配\n\n"
            "在 500 条 FAQ 中先用 TF-IDF 召回候选，再用双模型重排并展示融合结果。"
        )
        question = gr.Textbox(
            label="请输入您的问题",
            placeholder="例如：交社保高档和低档有什么区别？",
            lines=2,
        )
        submit = gr.Button("开始智能匹配", variant="primary")
        answer = gr.Markdown(label="模型推理结果")
        candidate = gr.Radio(label="选择要查看的候选答案", choices=[], visible=False)
        selection = gr.State({})
        chosen_answer = gr.Markdown(visible=False)
        fused_top = gr.Dataframe(
            headers=FUSED_HEADERS,
            datatype=["number", "str", "str", "number", "number", "number",
                      "number", "number", "number", "number"],
            label="融合排序 Top 5 候选问题", interactive=False,
        )
        lstm_top = gr.Dataframe(
            headers=TOP_FIVE_HEADERS, datatype=["number", "str", "str", "number"],
            label="Siamese BiLSTM Top 5 匹配结果", interactive=False,
        )
        gru_top = gr.Dataframe(
            headers=TOP_FIVE_HEADERS, datatype=["number", "str", "str", "number"],
            label="Siamese BiGRU Top 5 匹配结果", interactive=False,
        )
        with gr.Accordion("TF-IDF 召回 Top 5", open=False):
            lexical_top = gr.Dataframe(
                headers=TOP_FIVE_HEADERS, datatype=["number", "str", "str", "number"],
                label="TF-IDF 初步检索", interactive=False,
            )
        outputs = [answer, fused_top, lstm_top, gru_top, lexical_top, candidate,
                   selection, chosen_answer]
        candidate.input(show_chosen_answer, [candidate, selection], chosen_answer,
                        api_visibility="private")
        submit.click(faq_demo, question, outputs, api_name="match")
        question.submit(faq_demo, question, outputs, api_name="match_enter")
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="启动本机中文 FAQ 双模型匹配页面")
    parser.add_argument("--port", type=int, default=7860, help="本机监听端口")
    args = parser.parse_args()
    configure_local_runtime()
    try:
        api = FAQApiClient(os.getenv("FAQ_API_BASE_URL", DEFAULT_API_URL))
    except ValueError as error:
        parser.error(f"FAQ_API_BASE_URL {error}")
    print(f"Gradio 将调用 FAQ 后端 {api.base_url}。", flush=True)
    create_app(api).launch(
        server_name=LOOPBACK_HOST, server_port=args.port, share=False, root_path="",
        theme=dark_theme(), css="body { color-scheme: dark; }",
        app_kwargs=gradio_app_options(), footer_links=["api"],
    )


if __name__ == "__main__":
    main()
