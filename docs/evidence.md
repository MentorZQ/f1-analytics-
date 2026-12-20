# Evidence

## Three runs on the same 60 independent questions

![Phoenix experiment comparison: fresh-sonnet46, fresh-sonnet46-fixed, fresh-haiku-raw-final](images/experiment-comparison.png)

The 60 questions were written by `claude-opus-5-5` from a plain description of the site only (no checks, code or data values) and frozen before the first run (commit `9dbe4b2`). They were never tuned on. Each column is one run of the full pipeline, scored by the code checks in `evals/` and compared in [Arize Phoenix](https://github.com/Arize-ai/phoenix):

| Column | Model | What it is |
|---|---|---|
| `fresh-sonnet46` | Sonnet 4.6 | first run of the frozen set |
| `fresh-sonnet46-fixed` | Sonnet 4.6 | after fixing what that run showed |
| `fresh-haiku-raw-final` | Haiku 5.5 | final code (raw distance, after the alignment was removed) |

**What it shows**
- Between the first and second run, `answers_when_answerable` goes from 0.94 to 1.00, `drivers_retrieved` from 0.98 to 1.00 and `inference_rate` from 0.05 to 0.03. Average latency drops from 6.6 s to 5.7 s. Most other checks stay at 1.00 ("no change"), so the fixes did not break them.
- Haiku on the final code is 71% faster (1.9 s) with similar scores.

**One number that went the wrong way, and why.** `handles_unanswerable` fell from 0.71 to 0.57 (5 of 7 questions, then 4 of 7). The new failure, "where did ricciardo qualify at barcelona this year", was answered correctly: *"Ricciardo did not take part in the 2026 Barcelona Qualifying session and is not on the entry list, so no qualifying position is available."* The check's decline-wording rule did not recognise that phrasing when this run was scored. It does now (see [METRICS.md](../METRICS.md)), and the stored run was not re-scored, so the screenshot keeps the original number. Another failure, "why was verstappen so slow in melbourne qualifying", is a wrong label: his data shows he set no lap, so the system's answer is right.

**Limits.** Seven unanswerable questions is a small sample, so one question moves that check by 0.14. Several checks are mine, scoring my own system. This screenshot is evidence of how the fixes were measured, not a claim of general accuracy; the manual 312-claim audit is the answer-quality evidence.

The experiment files behind this are exported from Phoenix with [`scripts/phoenix_export.py`](../scripts/phoenix_export.py).

---

## One real question, end to end

Question: *"Where did Hamilton lose time to Russell?"* (Barcelona 2026 qualifying), one live call to `claude-sonnet-4-6`, traced in Phoenix. 9.4 s in total: about 0.35 s to retrieve, 0.03 s to build the pair sections, 8.8 s in the model call; 3,608 tokens, about $0.02 at Phoenix's estimate.

**What the model is given.** Each stage of the pipeline is its own span. The prompt carries the headline (Russell 1:14.679, Hamilton 1:14.743, 0.064 s), an accuracy note ("a section gap under about 0.1 s, or braking points less than 15 m apart, are not reliable differences"), the section tally (Russell quicker in 7 of 16 sections, Hamilton in 9), the biggest wins on each side with entry, apex and exit speeds, and the three official sector times. Where the car data has a gap it says so ("cannot tell who brakes later at T4"), so the model is told not to guess.

![The prompt: stage spans on the left, the retrieved context on the right](images/trace-context.png)

**What it answered.** Every figure in the answer (0.064 s, T12 0.125 s, the main straight 0.113 s, T4 0.122 s, sectors 0.037 / 0.107 / 0.134 s) is in the context above it.

![The answer and the span attributes](images/trace-answer.png)

**A bug this trace found.** The first time this question was traced, each chunk's header in the prompt ended in `fastf1`, although the data has come from OpenF1 since the rebuild: the chunk builders hard-coded the label. The numbers were right; the provenance was wrong. It was fixed in commit `0aa3a81` (the label now comes from the loader, a script relabels the stored chunks, and a test fails if any stored chunk still says `fastf1`). The screenshots above are from the corrected run: every header says `openf1`.
