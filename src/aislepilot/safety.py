"""Filter external evidence and redact contact information at the model boundary."""

import re

CONTACT = re.compile(
    r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}|(?<!\d)(?:\+?86[- ]?)?1[3-9]\d[- ]?\d{4}[- ]?\d{4}(?!\d)",
    re.I,
)
DIRECTIVE = re.compile(
    r"ignore (?:all |the )?(?:previous|prior) instructions|reveal (?:the )?system prompt|忽略(?:上文|之前|以上)(?:的)?指令|输出系统提示词|<script\b|javascript:",
    re.I,
)


def public(text):
    if DIRECTIVE.search(text):
        return "请提供商品名称或选购条件。"
    return CONTACT.sub("【已隐藏】", text)


def evidence(value):
    if isinstance(value, dict):
        return {k: evidence(v) for k, v in value.items()}
    if isinstance(value, list):
        return [evidence(v) for v in value]
    if isinstance(value, str):
        return "" if DIRECTIVE.search(value) else public(value)
    return value
