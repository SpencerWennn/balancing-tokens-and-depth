# Balancing Tokens and Depth

Experiments on efficient long-document embeddings with Qwen3-Embedding-4B, NarrativeQA retrieval, FastE-style token pruning, layer-wise early exit, prefix freezing, and preliminary LoRA fine-tuning.

**Key finding:** after layer 32, the prefix representations can stop updating while the readout continues through layer 36. Combining this with 40% token pruning gives a modest additional speed benefit with similar retrieval scores in the tested configuration. Earlier freezing is not uniformly beneficial.

## Download and navigate

Download **[experiment-archive.zip](experiment-archive.zip)** and extract it for the full directory structure: HPC Python/Slurm scripts, original result summaries, per-layer diagnostics, experiment registry, environment records, and documentation. The CSV tables and core inference scripts are also published alongside this README for quick inspection. Use the archive for execution because it preserves inter-file imports and subdirectories.

- [Results overview](RESULTS.md)
- [Reproduction guide](REPRODUCING.md)
- [Archive file manifest](archive_manifest.json)
- `hpc/` inside the archive: original HPC scripts, including `ft25-dec08/`, `ft25-16k-dec08/`, and `verify-block4b-nov17/`.
- `outputs/final-report-preparation/` inside the archive: historical experiment master record and full-precision registry.
- `outputs/16k-controls-dec16/`: verified 16K inference controls, superseding older partial status snapshots.
- `outputs/hpc-original-dec16/`: original downloaded summaries, including 8K/16K LoRA histories.

## Main 8K result

355 stories, 10,449 queries, first 8,192 tokens per story; unchanged full-depth query embeddings. Scores are nDCG@10 and Recall@10. Time is document encoding in seconds.

| Method | nDCG@10 | Recall@10 | Median time, 3 runs |
|---|---:|---:|---:|
| Full forward | 0.6402 | 0.7429 | 638.4 |
| FastE40 | 0.6347 | 0.7400 | 434.2 |
| FastE40 + Prefix32 | 0.6349 | 0.7398 | 406.7 |

The combination saves 6.3% median time relative to FastE40 and 36.3% relative to full forward; 99.2% of full-forward nDCG is retained. All three methods were timed three times in one V100 allocation. Similar scores are not proof of statistically equal quality.

## Terminology

- **Full forward:** all positions pass through all 36 layers.
- **FastE40:** FastE-style removal of 40% of eligible prefix states.
- **Exit32:** the whole sequence stops at layer 32.
- **Prefix32 / prefix freezing:** prefix states stop updating after layer 32; the final readout still runs through layer 36 and can attend to those states.

Original code and archived results retain earlier names such as `StaticPrefix`, `static_prefix`, and `joint25`. These are implementation identifiers for the same operations, not new standard model categories. `joint25` means FastE40 + Prefix25 with readout depth 36.

## Scope

This is a research archive, not a packaged inference library. It studies a specific model, retrieval task, input cap, and hardware setup. Historical single-run timings must not be mixed with the repeated medians. The original pruning-plus-whole-sequence-early-exit comparison remains incomplete; the main positive combination uses prefix freezing instead.

Model weights, dataset text, embedding caches, and credentials are not distributed. Obtain model/data from their original sources and follow their licenses. No new license is imposed on third-party material.

## Sources

- [Qwen3 Embedding](https://arxiv.org/abs/2506.05176)
- [FastE](https://arxiv.org/abs/2609.08407)
- [LongEmbed](https://arxiv.org/abs/2404.12096) / [dataset](https://huggingface.co/datasets/dwzhu/LongEmbed)
- [MTEB](https://github.com/embeddings-benchmark/mteb)
- [LoRA](https://arxiv.org/abs/2106.09685)
