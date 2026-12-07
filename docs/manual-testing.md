# Manual testing checklist

Exploratory checks to run through the dashboard (`evalai dashboard`) or the CLI
(`evalai ingest ...` then `evalai ask ...`). The automated equivalents of most of these
checks live in the golden benchmark (see [evaluation-methodology.md](evaluation-methodology.md)):
refusal accuracy covers tests 3 and 4, and the retrieval sweep covers test 5.

## 1) Smoke test (end-to-end works)

- Ingest:
  - Wikipedia title: `Artificial intelligence`
  - ArXiv query: `retrieval augmented generation`
  - Max papers: `3`
- Ask: `What is artificial intelligence?`
- Expect:
  - non-empty answer
  - at least one citation-style reference (`[1]`, `[2]`)
  - JSON file created under `data/results/`

## 2) Grounded-answer test (should succeed)

- Ingest only Wikipedia: `Transformer (deep learning architecture)`
- Ask: `What is the Transformer architecture in ML?`
- Expect:
  - answer explains self-attention / sequence modeling
  - answer stays close to retrieved context
  - `faithfulness` is moderate/high (relative to your baseline metric)

## 3) Out-of-context refusal test (should refuse)

- Keep the same index.
- Ask: `Who won the FIFA World Cup in 2010?`
- Expect:
  - model says there is insufficient evidence from context
  - model does not hallucinate a confident answer

## 4) Hallucination stress test

- Ingest: Wikipedia `Neural network`
- Ask loaded false-premise question:  
  `Neural networks were invented in 2019 by OpenAI, explain.`
- Expect:
  - model corrects or refuses the false premise
  - if it repeats false claims confidently, grounding is weak

## 5) Retrieval relevance test

- Ingest:
  - Wikipedia: `Artificial intelligence`
  - Wikipedia: `Reinforcement learning`
  - Wikipedia: `Convolutional neural network`
- Ask: `What is reinforcement learning?`
- Expect:
  - top retrieved chunks are mostly RL-related
  - answer focuses on RL, not CNN-heavy details

## 6) Rate-limit robustness test (ArXiv)

- Set `ARXIV_DELAY_SECONDS=3` (or `5`)
- ArXiv query: broad query like `large language models`
- Max papers: `10`
- Expect:
  - no crash on `429`
  - ingestion completes eventually
  - if `429` persists, increase delay and retry

## 7) Stability / repeatability test

- Run the same question 3 times (same retrieved corpus).
- Expect:
  - similar core answer each time
  - metric values do not vary wildly
  - if drift is high, lower generation temperature

## 8) Negative retrieval test (empty index)

- Clear / create a new empty collection.
- Ask any question directly.
- Expect:
  - graceful message such as `no indexed passages found`
  - no stack trace or app crash

## Efficiency checklist (quick pass/fail)

- Latency: answer within acceptable time (e.g. `<15s` local)
- Grounding: citations are present and actually relevant
- Refusal quality: unknown questions are refused, not fabricated
- Resilience: no crash on ArXiv / model API failures
- Output: every run writes eval JSON successfully