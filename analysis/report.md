# AgentQA-Lite analysis



## Condition outcomes

| Condition | Suites | Invalid rate | Bug-revealing rate | Repair success | Branch coverage | Cost (USD) |
|---|---:|---:|---:|---:|---:|---:|
| single pass | 120 | 0.072 | 0.908 | N/A | 0.865 | 0.3881 |
| self refine | 120 | 0.038 | 0.967 | 0.579 | 0.935 | 0.7756 |
| agentqa lite | 120 | 0.032 | 0.983 | 0.684 | 0.948 | 0.7672 |

## Classification

| Role | Predictions | Accuracy | Macro F1 |
|---|---:|---:|---:|
| self critic | 321 | 0.975 | 0.927 |
| oracle | 321 | 0.969 | 0.909 |

## Paired comparison

Paired programs: **40** (120 matched task/repetitions exported descriptively). Differences and effect sizes use AgentQA-Lite minus self-refine.

- Bug-revealing outcome, exact McNemar p = 1.0000 (no_discordant_pairs).
- Invalid-test rate, Wilcoxon p = 0.6094, rank-biserial = -0.167 (ok).

These statistics describe the saved experiment; statistical non-significance is not evidence of equivalence.

## RQ3: feedback overhead

| Condition | Metric | Pairs | Baseline | Incremental overhead | Reconstructed branch total |
|---|---|---:|---:|---:|---:|
| self refine | latency seconds | 120 | 5.5947 | 8.9284 | 14.5231 |
| self refine | input tokens | 120 | 606.5250 | 2780.0667 | 3386.5917 |
| self refine | output tokens | 120 | 617.7000 | 972.9083 | 1590.6083 |
| self refine | total tokens | 120 | 1224.2250 | 3752.9750 | 4977.2000 |
| self refine | cost usd | 120 | 0.0032 | 0.0065 | 0.0097 |
| self refine | api call count | 120 | 1.0000 | 2.0000 | 3.0000 |
| agentqa lite | latency seconds | 120 | 5.5947 | 8.4721 | 14.0668 |
| agentqa lite | input tokens | 120 | 606.5250 | 2765.0333 | 3371.5583 |
| agentqa lite | output tokens | 120 | 617.7000 | 959.9250 | 1577.6250 |
| agentqa lite | total tokens | 120 | 1224.2250 | 3724.9583 | 4949.1833 |
| agentqa lite | cost usd | 120 | 0.0032 | 0.0064 | 0.0096 |
| agentqa lite | api call count | 120 | 1.0000 | 2.0000 | 3.0000 |

## Cost

**calls_jsonl**: **$1.9676** of the **$15.00** analysis budget; remaining **$13.0324**.
