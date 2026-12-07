from evalai.metrics import (
    is_refusal,
    retrieval_metrics,
    score_faithfulness,
    score_hallucination,
    score_key_facts,
    score_refusal,
    score_relevancy,
)
from evalai.metrics.text import tokenize

CTX = ["The Transformer was introduced in 2017 and relies on multi-head self-attention."]


def test_tokenize_strips_citations_punctuation_and_stopwords():
    assert tokenize("The Transformer [1], introduced in 2017! [2, 3]") == [
        "transformer",
        "introduced",
        "2017",
    ]


def test_faithfulness_grounded_vs_unrelated():
    grounded = score_faithfulness("The Transformer relies on self-attention [1].", CTX)["score"]
    unrelated = score_faithfulness("Paris hosts the Louvre museum and Eiffel tower.", CTX)["score"]
    assert grounded == 1.0
    assert unrelated == 0.0


def test_faithfulness_edge_cases():
    assert score_faithfulness("anything", [])["score"] == 0.0
    assert score_faithfulness("", CTX)["score"] == 0.0


def test_hallucination_penalises_fabricated_terms():
    clean = score_hallucination("The Transformer relies on self-attention.", CTX)["score"]
    fabricated = score_hallucination(
        "The Transformer was invented by Vranken using cryogenic processors.", CTX
    )
    assert clean == 1.0
    assert fabricated["score"] < clean
    assert "vranken" in fabricated["unsupported"]


def test_hallucination_empty_answer_is_not_rewarded():
    # regression: an empty answer used to score 1.0 (perfectly grounded)
    assert score_hallucination("", CTX)["score"] == 0.0
    assert score_hallucination("   ", CTX)["score"] == 0.0


def test_relevancy():
    q = "When was the Transformer introduced?"
    assert score_relevancy(q, "The Transformer was introduced in 2017.")["score"] == 1.0
    assert score_relevancy(q, "Bananas are yellow.")["score"] == 0.0
    assert score_relevancy("", "x")["score"] == 0.0


def test_retrieval_metrics_chunk_level():
    retrieved = ["A", "B", "A", "C", "D"]
    m = retrieval_metrics(retrieved, ["A", "C"], k=5)
    assert m["precision_at_k"] == 0.6  # 3 of 5 chunks from relevant docs
    assert m["recall_at_k"] == 1.0
    assert m["hit_at_k"] == 1.0
    assert m["mrr"] == 1.0
    late = retrieval_metrics(["X", "Y", "C"], ["C"], k=3)
    assert late["mrr"] == round(1 / 3, 3)
    miss = retrieval_metrics(["X"], ["C"], k=1)
    assert miss == {"precision_at_k": 0.0, "recall_at_k": 0.0, "hit_at_k": 0.0, "mrr": 0.0}
    assert retrieval_metrics(["A"], [], k=1)["precision_at_k"] == 0.0


def test_key_facts_with_alternatives():
    facts = [["self-attention", "self attention"], "2017", "Vaswani"]
    r = score_key_facts("It uses self attention and appeared in 2017.", facts)
    assert r["score"] == round(2 / 3, 3)
    assert r["missing"] == ["Vaswani"]
    assert score_key_facts("x", [])["score"] is None


def test_key_facts_whole_word_only():
    assert score_key_facts("The year 20170 is wrong", ["2017"])["score"] == 0.0


REFUSALS = [
    "I do not have enough evidence in the provided context to answer this.",
    "The context does not contain information about the FIFA World Cup.",
    "The provided passages do not mention the capital of Australia.",
    "This premise is incorrect: the Transformer was introduced in 2017 by Google researchers.",
    "I cannot answer that based on the passages.",
    "There is no information about vitamin C in the context.",
    "That claim is not correct. LSTM was proposed in 1997.",
    "I don’t have enough evidence in the provided context to answer that question.",
    "The premise in the question is incorrect. BERT is **not** a decoder-only model.",
    "Based on the context, the question about Pride and Prejudice is not addressed.",
    "There is no specific information about the cost of pre-training BERT-Large.",
    "BERT is not described as a decoder-only model. Instead, it is encoder-only.",
]
ANSWERS = [
    "The Transformer was introduced in 2017 in the paper Attention Is All You Need [1].",
    "LSTM uses input, output and forget gates [2].",
    "Backpropagation applies the chain rule to compute gradients.",
    "GANs consist of a generator and a discriminator that play a zero-sum game.",
    "BERT doesn’t generate text left to right; it is trained with a masked objective [1].",
    "Q-learning is a model-free reinforcement learning algorithm [2].",
]


def test_refusal_detector():
    assert all(is_refusal(r) for r in REFUSALS)
    assert not any(is_refusal(a) for a in ANSWERS)
    assert not is_refusal("")


def test_score_refusal():
    assert score_refusal(REFUSALS[0], should_refuse=True)["score"] == 1.0
    assert score_refusal(ANSWERS[0], should_refuse=True)["score"] == 0.0
    assert score_refusal(ANSWERS[0], should_refuse=False)["score"] == 1.0
