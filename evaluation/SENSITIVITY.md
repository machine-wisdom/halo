# How much of each passage did the captions span?

Post hoc checks on the original three paired runs. Each cell shows stock → Naql-9B. A span is the union of recognized word positions assigned to surviving nonempty English commentary captions after replacements. The 80% check requires at least four fifths of the input positions in a passage. A model can claim a span without translating it faithfully.

| Subset | Passages | Any caption | At least 80% spanned | All words spanned |
|---|---:|---:|---:|---:|
| All | 375 | 7.38% → 97.60% | 5.16% → 95.29% | 4.36% → 89.16% |
| ali_jumaa | 76 | 3.95% → 100.00% | 2.19% → 96.49% | 1.75% → 89.04% |
| dar | 240 | 8.89% → 96.25% | 6.81% → 94.31% | 5.69% → 89.03% |
| sat | 59 | 5.65% → 100.00% | 2.26% → 97.74% | 2.26% → 89.83% |
| Exclude consumed-window matches | 375 | 7.38% → 97.60% | 5.16% → 95.29% | 4.36% → 89.16% |
| Exclude full-pool matches | 360 | 7.69% → 97.78% | 5.37% → 95.37% | 4.54% → 89.81% |

The two exclusion rows drop full transcript matches and passages sharing 12 consecutive normalized words with the indicated training set. This conservative filter can remove common phrases and cannot identify every paraphrase. The three executions use one checkpoint and the same passages. Counts below show the 80% threshold by seed.

- 20261208 stock covered at least 80% of the words in 19 of 375 passages.
- 20261208 trained covered at least 80% of the words in 357 of 375 passages.
- 20261209 stock covered at least 80% of the words in 22 of 375 passages.
- 20261209 trained covered at least 80% of the words in 357 of 375 passages.
- 20261210 stock covered at least 80% of the words in 17 of 375 passages.
- 20261210 trained covered at least 80% of the words in 358 of 375 passages.

Across both arms and three executions on the broader 419 scored passages, the service reported 13,206 requests, 17,685,266 prompt tokens and 928,344 completion tokens.
