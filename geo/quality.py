import json
import re
from decimal import Decimal

from .metrics import han_count

NUM = re.compile(r"\d+(?:[.,]\d+)*|[零〇一二三四五六七八九十百千万亿两]+")
QUOTES = re.compile(r'“([^”]*)”|「([^」]*)」|"([^"]*)"')


def quality(original, output, switch):
    text = output.strip()
    ratio = Decimal(len(re.sub(r"\s", "", text))) / len(re.sub(r"\s", "", original))
    reasons = []
    wrapped = text.startswith(("\x60\x60\x60", "~~~")) and text.endswith(
        ("\x60\x60\x60", "~~~")
    )
    if text.startswith(("{", "[")):
        try:
            wrapped = isinstance(json.loads(text), (list, dict))
        except ValueError:
            pass
    if (
        han_count(text) < 50
        or wrapped
        or re.match(r"^(以下是|改写结果|说明|分析)", text)
    ):
        reasons.append("空、短、封装正文或说明性开头")
    if ratio < Decimal(".75") or ratio > Decimal("1.35"):
        reasons.append("超过硬性长度边界")
    if reasons:
        return "returned", reasons
    upper = Decimal("1.30") if switch == "结构化摘要" else Decimal("1.20")
    if not Decimal(".80") <= ratio <= upper:
        reasons.append("超出正式长度区间")
    if switch == "量化表达" and set(NUM.findall(text)) - set(NUM.findall(original)):
        reasons.append("出现新数字")
    if switch == "直接引语" and any(
        m.group(m.lastindex) not in original for m in QUOTES.finditer(text)
    ):
        reasons.append("直接引语未逐字对应")
    return ("warning" if reasons else "ok"), reasons
