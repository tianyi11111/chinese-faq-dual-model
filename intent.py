"""Lightweight question-intent cues for disambiguating close FAQ candidates."""

import re

# Treat absent cues as unknown. Category names describe the requested information.
_PATTERNS = tuple((label, re.compile(pattern)) for label, pattern in (
    ("comparison", r"区别|差别|差异|异同|相比|相较|哪个更|哪种更|选[^？。！]{0,10}还是|有何不同|有什么不同"),
    ("definition", r"什么是|是什么意思|怎么定义|如何定义|指的是什么|是怎么回事|怎么理解|是干什么的|是什么险"),
    ("recommendation", r"怎么挑|怎么选|如何选|选购|挑选|该买哪|投哪种|有哪些方面.{0,4}考虑|买哪一款"),
    ("eligibility", r"条件|资格|满足.{0,8}要求|符合|哪些人可以|什么人能|参保人群|需要达到"),
    ("documents", r"材料|证明|单据|票据|要带什么|提交哪些|准备哪些|需要准备|要交哪些证件"),
    ("procedure", r"如何办理|怎么办理|怎么申请|如何申请|流程|步骤|办什么手续|怎么办手续|怎么转|如何转|怎么开|如何处理"),
    ("effects", r"后果|什么影响|有何影响|会怎样|会怎么样|有什么影响|是否影响|有什么联系"),
    ("amount", r"多少|百分之几|怎么算|怎么计算|如何计算|赔偿上限|赔偿限额|金额.{0,5}确定|赔多少"),
    ("timing", r"什么时候|何时|多久|多长时间|最晚|多久之内|什么时候之前"),
    ("coverage", r"承保什么|能保什么|保什么|主要保|能赔什么|保障范围|保险责任|适用范围|包含哪些|哪些.{0,8}能报"),
    ("necessity", r"需不需要|要不要|有没有必要|有必要|必须买|一定要买"),
    ("termination", r"解除.{0,4}合同|退保|终止.{0,4}合同"),
    ("types", r"有哪些种类|分[成为].{0,4}种|有哪几种|几大类|分哪几类|有哪几类"),
))
_PRODUCT_TITLE = re.compile(r"【[^】]*】")


def question_intents(text: str) -> frozenset[str]:
    question = _PRODUCT_TITLE.sub("", text)
    return frozenset(label for label, pattern in _PATTERNS if pattern.search(question))


def intent_agreement(query: frozenset[str], candidate: frozenset[str]) -> float:
    if not query or not candidate:
        return 0.0
    overlap = query & candidate
    if not overlap:
        return -1.0
    return len(overlap) / len(query)
