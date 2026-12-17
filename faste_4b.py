"""Paper-guided FastE implementation for batch-one Qwen3 embedding inference."""
import json
import math
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

ROOT = Path("/scratch/wen.sit/token-depth")
DATA = ROOT / "data/LongEmbed/narrativeqa"
MODEL = ROOT / "models/Qwen3-Embedding-4B"


def rows(name):
    with (DATA / name).open() as source:
        return [json.loads(line) for line in source]


class FastE:
    def __init__(self, model, special_ids):
        self.model = model
        self.special_ids = special_ids

    @torch.inference_mode()
    def forward(self, ids, ratio, placeholder=None, tp_blocks=8, exit_layer=None):
        # 单文档，无填充。SDPA 使用当前保留序列的因果顺序。
        model = self.model
        hidden = model.embed_tokens(ids)
        if placeholder is not None:
            hidden = torch.cat([placeholder.view(1, 1, -1), hidden], dim=1)
        positions = torch.arange(hidden.shape[1], device=ids.device)[None]
        rotary = model.rotary_emb(hidden, positions)
        protected = torch.zeros(ids.shape[1] - 1, device=ids.device, dtype=torch.bool)
        for token in self.special_ids:
            protected |= ids[0, :-1] == token
        if placeholder is not None:
            protected = torch.cat([protected.new_ones(1), protected])
        trace = {"trigger_block": None, "layer_lengths": []}
        depth = exit_layer or len(model.layers)
        for index, layer in enumerate(model.layers[:depth]):
            if placeholder is not None and 0 < index < tp_blocks:
                hidden = hidden.clone()
                hidden[:, 0] = hidden[:, -1].clone()
            if ratio and index >= 8 and trace["trigger_block"] is None:
                alignment = F.cosine_similarity(
                    hidden[:, -1].float(), hidden[:, :-1].float().mean(dim=1)
                ).item()
                if alignment >= 0.60 or index == depth - 1:
                    # 按 Qwen3 的真实 attention 路径计算 readout 对 prefix 的单行注意力。
                    normed = layer.input_layernorm(hidden)
                    attention = layer.self_attn
                    head_dim = attention.head_dim
                    query = attention.q_norm(
                        attention.q_proj(normed[:, -1:]).view(1, 1, -1, head_dim)
                    ).transpose(1, 2)
                    key = attention.k_norm(
                        attention.k_proj(normed[:, :-1]).view(1, -1,
                            model.config.num_key_value_heads, head_dim)
                    ).transpose(1, 2)
                    cos, sin = rotary
                    query, _ = apply_rotary_pos_emb(
                        query, query, cos[:, -1:], sin[:, -1:]
                    )
                    _, key = apply_rotary_pos_emb(
                        key, key, cos[:, :-1], sin[:, :-1]
                    )
                    key = repeat_kv(key, attention.num_key_value_groups)
                    logits = (query.float() @ key.float().transpose(-1, -2)) * attention.scaling
                    scores = logits.softmax(dim=-1).mean(dim=1)[0, 0]
                    prefix = hidden.shape[1] - 1
                    budget = max(1, round((1 - ratio) * prefix))
                    count = int(protected.sum())
                    if count > budget:
                        raise RuntimeError("Special tokens exceed prefix budget.")
                    scores[protected] = float("inf")
                    keep = scores.topk(budget).indices.sort().values
                    keep = torch.cat([keep, keep.new_tensor([prefix])])
                    hidden = hidden[:, keep]
                    positions = positions[:, keep]
                    rotary = tuple(item[:, keep] for item in rotary)
                    trace.update(trigger_block=index + 1, alignment=alignment,
                                 original_prefix=prefix, retained_prefix=budget)
            trace["layer_lengths"].append(hidden.shape[1])
            hidden = layer(
                hidden, attention_mask=None, position_ids=positions,
                position_embeddings=rotary, cache_position=positions[0],
                use_cache=False,
            )[0]
        vector = F.normalize(model.norm(hidden)[:, -1].float(), dim=1)
        return vector, trace


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=torch.float16,
        attn_implementation="sdpa",
    ).cuda().eval()
    runner = FastE(model, tokenizer.all_special_ids)
    docs, queries = rows("corpus.jsonl"), rows("queries.jsonl")

    def tokenize(text):
        return tokenizer(text, truncation=True, max_length=8192,
                         return_tensors="pt").input_ids.cuda()

    # 短输入和真实 8k 输入都验证逐层实现，失败则阻止后续作业。
    if os.environ.get("FASTE_VALIDATE") == "1":
        with torch.inference_mode():
            for text in ["A short model equivalence check.", docs[0]["text"]]:
                ids = tokenize(text)
                expected = F.normalize(model(ids, use_cache=False).last_hidden_state[:, -1].float(), dim=1)
                actual, _ = runner.forward(ids, 0)
                cosine = F.cosine_similarity(expected, actual).item()
                error = (expected - actual).abs().max().item()
                print("NO_PRUNING_CHECK", ids.shape[1], cosine, error, flush=True)
                assert cosine > 0.99999 and error < 0.001
                vector, trace = runner.forward(ids, 0.5)
                assert torch.isfinite(vector).all() and trace["trigger_block"] is not None
                assert trace["retained_prefix"] == max(1, round(0.5 * (ids.shape[1] - 1)))
                print("PRUNING_CHECK", trace, flush=True)
        print("FASTE_VALIDATION_PASSED", flush=True)
        return

    ratio = int(os.environ["REMOVAL_PERCENT"]) / 100
    cached = torch.load(ROOT / "baseline8192-queries-11602855.pt", weights_only=True)
    assert cached["qids"] == [row["qid"] for row in queries]
    query_vectors = cached["vectors"]
    gold = {}
    for row in rows("qrels.jsonl"):
        gold.setdefault(row["qid"], set()).add(row["doc_id"])
    runner.forward(tokenize(docs[0]["text"]), ratio)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    vectors, traces = [], []
    for index, row in enumerate(docs):
        vector, trace = runner.forward(tokenize(row["text"]), ratio)
        vectors.append(vector.cpu())
        traces.append({"doc_id": row["doc_id"], **trace})
        if (index + 1) % 50 == 0:
            print("DOCUMENTS_DONE", index + 1, flush=True)
    seconds = perf_counter() - start
    vectors = torch.cat(vectors)
    assert torch.isfinite(vectors).all()
    ranks = torch.argsort(query_vectors @ vectors.T, dim=1, descending=True, stable=True)[:, :10]
    ndcg = recall = 0.0
    for query, rank in zip(queries, ranks.tolist()):
        relevant = gold[query["qid"]]
        hits = [docs[i]["doc_id"] in relevant for i in rank]
        recall += sum(hits) / len(relevant)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(relevant))))
        ndcg += sum(hit / math.log2(i + 2) for i, hit in enumerate(hits)) / ideal
    report = {
        "method": "paper_guided_FastE", "model": MODEL.name, "document_limit": 8192,
        "removal_ratio": ratio, "warmup_blocks": 8, "threshold": 0.60,
        "reference_query_job": "11602855", "batch_size": 1,
        "gpu": torch.cuda.get_device_name(), "documents": len(docs), "queries": len(queries),
        "document_seconds": seconds, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "ndcg_at_10": ndcg / len(queries), "recall_at_10": recall / len(queries),
        "mean_trigger_block": sum(t["trigger_block"] for t in traces) / len(traces),
    }
    stem = f"faste4b-{int(ratio * 100)}-{os.environ['SLURM_JOB_ID']}"
    (ROOT / f"{stem}.json").write_text(json.dumps(report, indent=2))
    (ROOT / f"{stem}-traces.json").write_text(json.dumps(traces))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
