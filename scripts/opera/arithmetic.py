"""Flag simple contradictions for review. Never edit or discard response text."""

import operator
import re
from fractions import Fraction

OPS = {
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
    "=": operator.eq,
    "!=": operator.ne,
}
CALC = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
NUMBER = r"[0-9]{1,16}(?:\.[0-9]{1,12})?"
TERM = rf"{NUMBER}(?:\s*[-+*/]\s*{NUMBER})?"
# Look ahead for comparison chains, e.g. 3 < 9 < 4.
COMPARE = re.compile(
    rf"(?=(?<![a-zA-Z0-9_.])({TERM})\s*(<=|>=|!=|=|<|>)\s*({TERM})(?![a-zA-Z0-9_]|\.\d))"
)
NORMALIZE = {
    "≤": "<=",
    "≥": ">=",
    "≠": "!=",
    "×": "*",
    "÷": "/",
    "−": "-",
    "＝": "=",
    r"\times": "*",
    r"\div": "/",
    r"\lt ": "<",
    r"\gt ": ">",
    r"\leq": "<=",
    r"\geq": ">=",
}


def value(expr):
    pieces = re.split(r"([-+*/])", expr.replace(" ", ""))
    if len(pieces) == 1:
        return Fraction(pieces[0])
    a, op, b = pieces
    return CALC[op](Fraction(a.strip()), Fraction(b.strip()))


def warnings_for(text):
    cleaned = text
    for symbol, replacement in NORMALIZE.items():
        cleaned = cleaned.replace(symbol, replacement)
    findings = []
    for match in COMPARE.finditer(cleaned):
        left, op, right = match.groups()
        before = cleaned[: match.start(1)].rstrip()
        after = cleaned[match.end(3) :].lstrip()
        if before.endswith(tuple("+-*/^,.√%")) or after.startswith(tuple("+-*/^(%")):
            continue
        if re.match(r",\d{3}\b|\.{2}|…|又\s*\d|余\s*\d", after):
            continue
        if re.search(r"\d[:：]$", before) or re.match(r"[:：]\d", after):
            continue
        if re.match(r"(?i)is (false|incorrect|wrong)\b|不成立|是错误", after):
            continue
        try:
            correct = OPS[op](value(left), value(right))
        except ZeroDivisionError:
            correct = False
        if not correct:
            findings.append(cleaned[match.start(1) : match.end(3)])
    return findings


def check_solution(y):
    return sorted(
        set(
            warnings_for(y["correct_answer_explanation"])
            + [
                expr
                for v in y["analysis"].values()
                if v["is_correct"]
                for expr in warnings_for(v["reasoning"])
            ]
        )
    )


MISMATCH = re.compile(
    r"(?:数值|结果|与[该此]?选项[A-Z]?|与答案|与题目).{0,12}?(?:不匹配|不符|不一致|对不上)"
    r"|(?:does not|doesn't|cannot) (?:match|yield|produce|explain)",
    re.IGNORECASE,
)


def distractor_warnings(y):
    # A misconception can itself contain a wrong equation. Flag only explicit
    # admissions that an explanation does not account for its chosen option.
    return [
        "inspect diagnosis " + key
        for key, v in y["analysis"].items()
        if not v["is_correct"] and MISMATCH.search(v["reasoning"])
    ]
