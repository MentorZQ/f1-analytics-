# Two bugs that looked right

Both stories are about the same thing: numbers that were real, consistent and wrong. The system answers questions from telemetry, so a wrong number in the context becomes a confident wrong answer. Neither bug was found by reading the answers. Both were found by checking the numbers against something the system did not produce.

Every figure below is from the repo ([README.md](../README.md), [METRICS.md](../METRICS.md)), and the commit that made each change is named.

---

## 1. The 0.4 s gain on a straight

**What looked right.** A question about Russell and Hamilton at Barcelona got a detailed, well-grounded answer. It said one driver gained 0.4 s on a single straight. The figure was in the context the model was given, so the model reported it correctly. Every number came from real telemetry, and the section breakdown read as plausible.

**Why it was wrong.** Russell and Hamilton were only 0.064 s apart over the whole lap (official time). Nobody gains four tenths on one straight against someone they beat by six hundredths in total, because the parts of a lap cannot add up to more than the lap.

The cause was in the code that splits a lap into sections, which the model had written. The geometry detection produced overlapping 80 m zones at every corner-to-straight boundary, so each boundary region was counted twice. The language model did nothing wrong. It faithfully repeated what the context said, and the context was bad. That is why the error was hard to catch: faithfulness checks pass when the answer matches the context, and here it did.

**How it was proved.** By asking whether the sections sum to the lap gap. They did not.

**The fix.** Every boundary was moved to a shared midpoint, times were interpolated at the exact boundary distance instead of the nearest telemetry sample, and synthetic sections were added for the uncovered start and end of the lap.

**What now catches it.** Summing `time_delta_s` across all sections for each pair and comparing it to the lap-time gap ([METRICS.md, Section time accuracy](../METRICS.md)). Result: within 1 ms for all top-10 driver pairs at Barcelona and Melbourne, and the Barcelona Russell–Hamilton sections sum to 0.063 s against an official 0.064 s.

---

## 2. The correction that was worse than doing nothing

**What looked right.** After a visitor-style doubt ("were Antonelli and Russell really trading two tenths here and there over Melbourne?"), I checked how accurate the corner-by-corner gaps are. Matching each driver's speed trace to the field's median trace suggested every lap's distance axis was off by 6 to 8 m. A one-parameter correction (a bulge, zero at the start and finish line) moved several section gaps a lot, such as Barcelona T4 from -0.122 s to +0.026 s and Melbourne T3 from +0.164 s to -0.036 s, while keeping the lap total. It looked convincing, and it was shipped (commit `ba3de22`).

**Why it was wrong.** Speed-trace matching cannot tell an axis error from a real driving difference: a car that brakes later or carries more speed also needs a shift to match the median.
**How it was proved.** By testing against data it had not been fitted on: the official sector times. The timing loops sit at fixed places on the track, so when a car's clock reaches its official S1 and S1+S2 times, the telemetry's cumulative gap to another car should equal the official sector gap.

| Session (vs one reference driver) | Mean error of the cumulative gap at the S1 / S2 loop, raw | After the correction |
|---|---|---|
| Melbourne | 0.103 s / 0.058 s | 0.089 s / 0.148 s |
| Barcelona | 0.062 s / 0.066 s | 0.113 s / 0.094 s |
| Monza | 0.031 s / 0.018 s | 0.061 s / 0.062 s |

The correction made the gap at the loops worse in 5 of 6 comparisons. The raw positions at the loops already agreed to 2 to 6 m. A second idea, stretching each lap's clock to hit the official sector times, was mixed (better at Barcelona, worse at Melbourne, neutral at Monza), so it was not adopted either.

**The decision.** The alignment code was removed (commit `6009705`), the saved examples and the data-generated question set were regenerated on the raw data (v7), and the section of METRICS.md that had reported the fix was rewritten to say it was wrong.

**What it left behind.** A measured limit, not a guess: the telemetry's cumulative gap is off by about 0.02 to 0.10 s on average (90th percentile 0.04 to 0.18 s). A section gap is a difference of two such errors, so gaps under about 0.1 s are treated as noise and gaps of 0.2 s or more are usually real. The three sector times are exact. Two braking points count as different only if they are more than 15 m apart, and the context carries an accuracy note that tells the model this.

---

## What the two have in common

- **The check came from outside the thing being checked.** Story 1 used the lap total, which the section code did not produce. Story 2 used the official sector times, which the correction was not fitted on.
- **Consistency was not evidence.** In both, the output was internally consistent and cited real data.
- **The result was kept even when it was inconvenient.** The first story added a permanent check. The second removed working-looking code and published that the earlier claim had been wrong.

## Where the evidence lives

- Section-sum check and boundary results: [METRICS.md, Data Accuracy](../METRICS.md)
- The full account and tables for story 2: [METRICS.md, "How accurate are the section gaps?"](../METRICS.md)
- Answer quality, measured separately by reading every claim: 312 claims checked by hand, 18 unsupported, none fabricated ([README.md, Evaluation](../README.md)). Retrieval MRR on the 18-question set is partly circular (the labels use the same signal the reranker boosts), so it is not offered here as evidence of answer quality.
