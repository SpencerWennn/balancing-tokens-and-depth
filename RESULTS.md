# Verified results and evidence

## 8K repeated timing

Source: `outputs/verify-block4b/timing-complete-verified.json`, Slurm 11964971. Three runs per method in one V100 allocation; order varied, not all permutations tested.

| Method | nDCG@10 | Recall@10 | Median seconds | Min–max seconds |
|---|---:|---:|---:|---:|
| Full forward | 0.6402 | 0.7429 | 638.4 | 638.3–639.5 |
| FastE40 | 0.6347 | 0.7400 | 434.2 | 433.6–435.3 |
| FastE40 + Prefix32 | 0.6349 | 0.7398 | 406.7 | 406.4–407.4 |

## What the controls establish

- Exit32 yields nDCG 0.4643. Continuing the readout to 36 with the layer-32 prefix unchanged yields 0.6412.
- Blocking the readout's access to that frozen prefix in layers 33–36 reduces nDCG to 0.4572. Continued access matters in this configuration; this does not identify every cause of losses at earlier freezing depths.
- Encoding both queries and documents at layer 32 yields nDCG 0.3755. Matching depths does not restore quality here.
- FastE40 + Prefix18/22/25/32 yields nDCG 0.5815/0.5954/0.6182/0.6349. Stronger pruning alone can be preferable to early freezing; see the historical CSV for both quality metrics and timing caveats.

## 8K preliminary LoRA

| Configuration | nDCG before | nDCG after | Recall before | Recall after |
|---|---:|---:|---:|---:|
| Exit25 | 0.3255 | 0.3910 | 0.4713 | 0.5452 |
| FastE40 + Prefix25 | 0.6182 | 0.6181 | 0.7212 | 0.7252 |

256 training stories, 64 validation stories, separate 355-story test corpus; one seed, one learning rate. The loss matches document vectors from the original full-forward model. Adapter layer locations differ between configurations. No general claim that fine-tuning succeeds or fails follows from this limited comparison.

## 16K inference controls

Source: `outputs/16k-controls-dec16/verified_results.json` and original `outputs/hpc-original-dec16/ft25-16k-dec08/inference-controls-12518261/summary.json`.

| Method | nDCG@10 | Recall@10 | Seconds |
|---|---:|---:|---:|
| Full forward | 0.6793 | 0.7777 | 1578.6 |
| Exit32 | 0.4954 | 0.6448 | 1416.5 |
| Prefix32 | 0.6802 | 0.7785 | 1428.8 |
| FastE40 | 0.6685 | 0.7681 | 990.3 |
| FastE40 + Prefix32 | 0.6691 | 0.7677 | 899.0 |
| Prefix25, no pruning | 0.6620 | 0.7645 | 1159.3 |

One timing measurement per method. Accelerated methods share an allocation; full forward is cached from the successful baseline stage of another job. The combination saves 9.2% time relative to FastE40 in this measurement. The 16K fine-tuning summaries are archived separately and are not part of these conclusions.

## Reading the archive

Full-precision CSV/JSON values take precedence over rounded prose. Earlier registry and status snapshots record what was known then; the December 16 collected 16K results supersede partial December 8 observations. The master registry contains reused controls and layer-level entries, not that many independent experiments.
