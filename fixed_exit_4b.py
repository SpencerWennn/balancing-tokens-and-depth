"""Full-forward NarrativeQA retrieval with one prefix embedding per story."""
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoModel, AutoTokenizer


ROOT = Path("/scratch/wen.sit/token-depth")
DATA = ROOT / "data/LongEmbed/narrativeqa"
MODEL = ROOT / "models" / os.environ.get("EMBED_MODEL", "Qwen3-Embedding-0.6B")
INSTRUCTION = "Given a question about a story, retrieve the relevant story that answers the question"


def read_rows(name):
    with (DATA / name).open() as source:
        return [json.loads(line) for line in source]


def main():
    reference_job = os.environ.get("PREFIX_REFERENCE_JOB")
    exit_layer = int(os.environ.get("PREFIX_EXIT_LAYER", "0"))
    matched_query = os.environ.get("MATCHED_QUERY") == "1"
    if exit_layer and not reference_job:
        raise ValueError("Fixed early exit requires a reference job.")
    docs = read_rows("corpus.jsonl")
    queries = read_rows("queries.jsonl")
    relevant = {}
    for row in read_rows("qrels.jsonl"):
        relevant.setdefault(row["qid"], set()).add(row["doc_id"])
    assert len(docs) == 355 and len(queries) == 10449
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, padding_side="left", truncation_side="right"
    )
    model = AutoModel.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=torch.float16, attn_implementation="sdpa"
    ).cuda().eval()
    if exit_layer:
        if not 0 < exit_layer < len(model.layers):
            raise ValueError("Exit layer must be within the model depth.")
        # Keep the original final RMSNorm after the last executed block.
        model.layers = model.layers[:exit_layer]
        print("Executed Transformer layers:", len(model.layers), flush=True)

    @torch.inference_mode()
    def encode(texts, limit, batch_size):
        vectors = []
        tokens = 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for i in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[i:i + batch_size], padding=True, truncation=True,
                max_length=limit, return_tensors="pt",
            )
            tokens += int(batch.attention_mask.sum())
            states = model(**batch.to("cuda"), use_cache=False).last_hidden_state
            vectors.append(torch.nn.functional.normalize(states[:, -1].float(), dim=1).cpu())
        return torch.cat(vectors), {
            "tokens": tokens, "seconds": perf_counter() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }

    print("GPU:", torch.cuda.get_device_name(), flush=True)
    longest_probe = next(row["text"] for row in docs if len(row["text"]) > 100000)
    _, probe_cost = encode([longest_probe], 8192, 1)
    print("Warm-up:", probe_cost, flush=True)
    if reference_job and not exit_layer:
        vectors = []
        tokens = chunks = 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        with torch.inference_mode():
            for row in docs:
                ids = tokenizer.encode(row["text"], truncation=False, verbose=False)
                windows = [
                    ids[min(offset, max(0, len(ids) - 8192)):
                        min(offset, max(0, len(ids) - 8192)) + 8192]
                    for offset in range(0, len(ids), 8192)
                ]
                pooled = []
                for window in windows:
                    input_ids = torch.tensor([window], device="cuda")
                    state = model(input_ids=input_ids, use_cache=False).last_hidden_state
                    pooled.append(state[0, -1].float())
                    tokens += len(window)
                chunks += len(windows)
                vectors.append(torch.nn.functional.normalize(
                    torch.stack(pooled).mean(dim=0), dim=0
                ).cpu())
        doc_vectors = torch.stack(vectors)
        doc_cost = {
            "tokens": tokens, "chunks": chunks, "seconds": perf_counter() - start,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        }
    else:
        doc_vectors, doc_cost = encode([row["text"] for row in docs], 8192, 1)
    print("Documents:", doc_cost, flush=True)
    if reference_job and not matched_query:
        cached = torch.load(ROOT / f"baseline8192-queries-{reference_job}.pt",
                            map_location="cpu", weights_only=True)
        assert cached["qids"] == [row["qid"] for row in queries]
        query_vectors, query_cost = cached["vectors"], None
    else:
        query_vectors, query_cost = encode(
            [f"Instruct: {INSTRUCTION}\nQuery:{row['text']}" for row in queries], 512, 32
        )
    assert torch.isfinite(doc_vectors).all() and torch.isfinite(query_vectors).all()
    rankings = torch.argsort(query_vectors @ doc_vectors.T, descending=True, stable=True)[:, :10]
    ndcg = recall = 0.0
    for query, ranking in zip(queries, rankings.tolist()):
        gold = relevant[query["qid"]]
        hits = [docs[index]["doc_id"] in gold for index in ranking]
        recall += sum(hits) / len(gold)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(gold))))
        ndcg += sum(hit / math.log2(i + 2) for i, hit in enumerate(hits)) / ideal
    report = {
        "method": ("fixed_early_exit" if exit_layer else
                   "full_document_window_mean" if reference_job else "prefix"),
        "exit_layer": exit_layer or None,
        "query_exit_layer": exit_layer if matched_query else None,
        "model": MODEL.name,
        "reference_job": reference_job,
        "document_limit": 8192, "query_limit": 512, "query_instruction": INSTRUCTION,
        "documents": len(docs), "queries": len(queries), "gpu": torch.cuda.get_device_name(),
        "document_batch_size": 1, "query_batch_size": 32,
        "document_encoding": doc_cost, "query_encoding": query_cost,
        "ndcg_at_10": ndcg / len(queries), "recall_at_10": recall / len(queries),
    }
    job = os.environ["SLURM_JOB_ID"]
    if not reference_job:
        torch.save({"qids": [q["qid"] for q in queries], "vectors": query_vectors},
                   ROOT / f"baseline8192-queries-{job}.pt")
    output = json.dumps(report, indent=2)
    stem = (f"exit{exit_layer}-8192" if exit_layer else
            "pcw8192" if reference_job else "baseline8192")
    if matched_query:
        stem += "-matched-query"
    if MODEL.name != "Qwen3-Embedding-0.6B":
        stem += f"-{MODEL.name}"
    (ROOT / f"{stem}-{job}.json").write_text(output + "\n")
    print(output, flush=True)


if __name__ == "__main__":
    main()
