"""Claude checks that each answer unit is supported by the text it cites.

One short call per attempt: the input is only the answer units and their cited
excerpts, never the whole retrieved chunks.
"""

import json
import os
import re

import anthropic

DEFAULT_MODEL = "claude-sonnet-5-6"
PASS_SCORE = 80
PROMPT = """
당신은 RAG 답변 검수자입니다. 번호가 붙은 답변 조각마다 [인용 근거]만으로 주장·수치·단위가
확인되는지 판정하세요. 인용 근거가 없는데 사실을 말하는 조각, 근거와 수치·단위가 다른 조각은 문제입니다.
답변을 고쳐 쓰지 마세요. JSON만 출력:
{"score": 0~100 정수, "bad": [{"i": 조각번호, "why": "짧은 이유"}]}
""".strip()


def evaluate(question, units):
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    model = os.getenv("CLAUDE_EVAL_MODEL") or DEFAULT_MODEL
    lines = []
    for i, unit in enumerate(units):
        evidence = " / ".join(unit["excerpts"]) or "(인용 없음)"
        lines.append(f"[{i}] {unit['text'].strip()}\n인용 근거: {evidence}")
    try:
        with anthropic.Anthropic(api_key=key, timeout=40, max_retries=0) as client:
            message = client.messages.create(
                model=model, max_tokens=1500, system=PROMPT,
                thinking={"type": "adaptive"}, extra_body={"output_config": {"effort": "low"}},
                messages=[{"role": "user", "content": f"[질문] {question}\n\n" + "\n\n".join(lines)}],
            )
        text = "".join(block.text for block in message.content if block.type == "text")
        verdict = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        bad = {int(item["i"]): str(item.get("why", "")) for item in verdict.get("bad", [])
               if 0 <= int(item["i"]) < len(units)}
        score = max(0, min(100, int(verdict["score"])))
        return {"model": model, "score": score, "bad": bad, "passed": score >= PASS_SCORE and not bad}
    except (anthropic.APIError, AttributeError, KeyError, ValueError, TypeError):
        return {"model": model, "error": "평가를 완료하지 못했습니다."}
