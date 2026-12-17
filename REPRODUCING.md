# Reproduction guide

This archive preserves research scripts actually used on Northeastern Explorer. It is not an install-and-run package. Do not rerun historical submission scripts without reviewing their paths, resource account, job dependencies, and output names.

## Environment and inputs

The official baseline audit recorded PyTorch 2.8.0+cu126, Transformers 4.51.3, MTEB 1.38.32, datasets 3.6.0, and sentence-transformers 4.1.0. See `environment/mteb-pip-freeze.txt` and `outputs/mteb-audit/runtime-versions.json`; the fine-tuning environment additionally requires PEFT. Training/runtime setup is recorded in the original Slurm scripts, which may use node-local copies of the environment.

Original project root: `/scratch/wen.sit/token-depth`. Update this root and all related absolute paths if using another account or system. `hpc/` mirrors script placement relative to that root.

Obtain `Qwen/Qwen3-Embedding-4B` from Hugging Face and the NarrativeQA retrieval files from `dwzhu/LongEmbed`. The dataset revision used by the project is `10039a580487dacecf79db69166e17ace3ede392`. `hpc/download_assets.py` is the original 0.6B/data downloader; the 4B weights must be obtained separately. Keep `corpus.jsonl`, `queries.jsonl`, and `qrels.jsonl` in `data/LongEmbed/narrativeqa/`.

Use the original text including existing HTML, one prefix vector per story, right truncation, left padding for batches, and the same query instruction:

> Given a question about a story, retrieve the relevant story that answers the question

Queries are formatted as `Instruct: <instruction>
Query:<question>`, capped at 512 tokens. No original query exceeded the cap. Normalize vectors to unit length, then rank dot products.

## Experiment order

1. Inspect `check_data.py` and `profile_token_lengths.py`; verify 355 stories, 10,449 queries, and one relevant story per query.
2. Run a full-forward baseline to create query/document vectors. The original 4B launch is captured in `matched_and_4b_baseline.py`; inspect its code before running because it also includes the 0.6B matched-depth control. Several later scripts refer explicitly to the original cache filename `baseline8192-queries-11602855.pt`; point them at the newly generated cache.
3. `faste_4b.py`, `fixed_exit_4b.py`, and `layer_readout_4b.py` cover pruning, early exit, and layer diagnostics. Review each script's arguments/environment variables rather than assuming a shared interface.
4. `static_prefix_4b.py`, `joint_faste_static_4b.py`, `prefix25_comparison.py`, and `freeze_depth_sweep.py` cover prefix freezing and combinations.
5. Use the code under `verify-block4b-nov17/` for the repeated-timing and blocked-prefix experiments. It contains the actual run scripts and local copies of imported implementations.
6. `ft25-dec08/prepare_data.py` prepares 256 training and 64 validation stories, excluding the test stories. Review its source and split checks before creating any new split. `experiment.py teacher` creates teacher caches; `experiment.py ee25` and `experiment.py joint25` run the two 8K LoRA experiments. `test_routes.py` provides CPU checks before GPU allocation.
7. `ft25-16k-dec08/experiment.py` uses the same split, 16K input limits, and separate teacher caches. Modes include `teacher`, `controls`, `ee25`, and `joint25`; inspect the dependencies on the 8K validation-query cache. Archived submission job IDs refer to completed historical jobs and should be replaced for new work.

## Validation and measurement

Retain the built-in full-forward equivalence, gradient, fallback-trigger, and adapter-merge checks. Run CPU checks before reserving a GPU. Do not run long GPU workloads on login nodes.

Time document tokenization, transfers, forward computation, and normalization consistently, excluding loading, warm-up, query encoding, retrieval scoring, and saving. Repeat methods in one GPU allocation for a controlled timing comparison. Cached vectors/checkpoints are not in this repository and must be regenerated; no new full HPC rerun was performed merely to publish this archive.
