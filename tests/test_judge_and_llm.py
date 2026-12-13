from evalai.llm import get_client, strip_reasoning
from evalai.metrics.judge import extract_json, judge_answer, parse_judgement
from evalai.rag.generator import build_messages, format_context, generate


def test_extract_json_variants():
    assert extract_json('{"judge_score": 0.5}') == {"judge_score": 0.5}
    assert extract_json('```json\n{"judge_score": 1}\n```') == {"judge_score": 1}
    assert extract_json('Sure! Here you go: {"grounded": true} hope that helps') == {
        "grounded": True
    }
    assert extract_json("not json") == {}


def test_parse_judgement_clamps_and_defaults():
    j = parse_judgement('{"judge_score": 3, "hallucination_risk": "LOW", "grounded": true}')
    assert j["judge_score"] == 1.0 and j["hallucination_risk"] == "low" and j["grounded"]
    bad = parse_judgement("garbage")
    assert bad["judge_score"] == 0.0 and bad["hallucination_risk"] == "high" and not bad["parsed"]
    weird = parse_judgement('{"judge_score": "abc", "hallucination_risk": "extreme"}')
    assert weird["judge_score"] == 0.0 and weird["hallucination_risk"] == "high"


def test_judge_answer_uses_client(fake_client, retrieved):
    client = fake_client(
        {
            "judge": '{"judge_score": 0.9, "grounded": true, "hallucination_risk": "low", "why": "ok"}'
        }
    )
    out = judge_answer("q?", retrieved, "answer", client=client, judge_model="judge")
    assert out["judge_score"] == 0.9 and out["grounded"]
    prompt = client.calls[0][1][0]["content"]
    assert "[1] wikipedia | Transformer (deep learning)" in prompt


def test_strip_reasoning():
    assert strip_reasoning("<think>hmm\nlong</think>\nFinal answer") == "Final answer"
    assert strip_reasoning("plain") == "plain"


def test_prompt_contains_numbered_context(retrieved):
    ctx = format_context(retrieved)
    assert ctx.startswith("[1] wikipedia | Transformer")
    assert "[2] wikipedia | Long short-term memory" in ctx
    msgs = build_messages("What is an LSTM?", retrieved)
    assert msgs[0]["role"] == "system" and "ONLY" in msgs[0]["content"]
    assert msgs[1]["content"].endswith("Question: What is an LSTM?")
    assert format_context({"documents": [], "metadatas": []}) == "No context retrieved."


def test_generate_passes_through(fake_client, retrieved):
    client = fake_client({"m": "An answer [1]"})
    res = generate("q", retrieved, client, "m")
    assert res.text == "An answer [1]" and res.model == "m"


def test_get_client_rejects_unknown_provider():
    import pytest

    with pytest.raises(ValueError):
        get_client("nope")


def test_openai_client_retries_when_reasoning_exhausts_budget():
    from types import SimpleNamespace

    from evalai.llm.openai_client import OpenAICompatibleClient

    budgets = []

    def create(**kwargs):
        budgets.append(kwargs["max_tokens"])
        done = kwargs["max_tokens"] >= 1024
        msg = SimpleNamespace(content="Final answer [1]" if done else "")
        choice = SimpleNamespace(message=msg, finish_reason="stop" if done else "length")
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=kwargs["max_tokens"])
        return SimpleNamespace(choices=[choice], usage=usage)

    client = OpenAICompatibleClient(base_url="http://localhost:1/v1", api_key="test")
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    result = client.chat("m", [{"role": "user", "content": "q"}], max_tokens=256)
    assert budgets == [256, 512, 1024]
    assert result.text == "Final answer [1]" and result.finish_reason == "stop"
