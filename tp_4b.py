"""Token-prepending transfer pilot and sequential FastE combination."""
import json
import math
import os
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from faste_4b import DATA, MODEL, ROOT, FastE, rows

INSTRUCTION = "Given a question about a story, retrieve the relevant story that answers the question"


def score(query_vectors, vectors, docs, queries, gold):
    ranks = torch.argsort(query_vectors @ vectors.T, descending=True, stable=True)[:, :10]
    ndcg = recall = 0.0
    for query, rank in zip(queries, ranks.tolist()):
        relevant = gold[query["qid"]]
        hits = [docs[i]["doc_id"] in relevant for i in rank]
        recall += sum(hits) / len(relevant)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(relevant))))
        ndcg += sum(hit / math.log2(i + 2) for i, hit in enumerate(hits)) / ideal
    return {"ndcg_at_10": ndcg / len(queries), "recall_at_10": recall / len(queries)}


@torch.inference_mode()
def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
    model = AutoModel.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=torch.float16, attn_implementation="sdpa"
    ).cuda().eval()
    generator = torch.Generator(device="cuda").manual_seed(42)
    placeholder = torch.randn(model.config.hidden_size, generator=generator, device="cuda",
                              dtype=torch.float16) * model.config.initializer_range
    runner = FastE(model, tokenizer.all_special_ids)
    docs, queries = rows("corpus.jsonl"), rows("queries.jsonl")
    cached = torch.load(ROOT / "baseline8192-queries-11602855.pt", weights_only=True)
    assert cached["qids"] == [q["qid"] for q in queries]
    gold = {}
    for row in rows("qrels.jsonl"):
        gold.setdefault(row["qid"], set()).add(row["doc_id"])

    def doc_ids(text):
        return tokenizer(text, truncation=True, max_length=8192,
                         return_tensors="pt").input_ids.cuda()

    # 用标准 model.forward 的 hooks 独立核对 TP 的逐层前向实现。
    pst_positions = None
    def copy_readout(layer, args, kwargs):
        hidden = args[0].clone()
        hidden[torch.arange(hidden.shape[0], device="cuda"), pst_positions] = hidden[:, -1].clone()
        return (hidden,) + args[1:], kwargs

    handles = [layer.register_forward_pre_hook(copy_readout, with_kwargs=True)
               for layer in model.layers[1:8]]
    ids = doc_ids(docs[0]["text"])
    embeddings = torch.cat([placeholder.view(1, 1, -1), model.embed_tokens(ids)], dim=1)
    pst_positions = torch.zeros(1, dtype=torch.long, device="cuda")
    expected = F.normalize(model(inputs_embeds=embeddings, use_cache=False).last_hidden_state[:, -1].float(), dim=1)
    for handle in handles:
        handle.remove()
    actual, _ = runner.forward(ids, 0, placeholder)
    error = (expected - actual).abs().max().item()
    assert error < 0.001
    print("TP_FORWARD_CHECK_PASSED", error, flush=True)

    # TP 的完整深度查询只生成一次，各文档方案共用。
    handles = [layer.register_forward_pre_hook(copy_readout, with_kwargs=True)
               for layer in model.layers[1:8]]
    query_start = perf_counter()
    query_vectors = []
    for offset in range(0, len(queries), 32):
        texts = [f"Instruct: {INSTRUCTION}\nQuery:{q['text']}" for q in queries[offset:offset + 32]]
        batch = tokenizer(texts, padding=True, truncation=True, max_length=512,
                          return_tensors="pt").to("cuda")
        # 左侧填充后，在每条查询首个有效位置之前插入占位状态。
        lengths = batch.attention_mask.sum(dim=1)
        embeds = model.embed_tokens(batch.input_ids)
        embeds = torch.cat([torch.zeros_like(embeds[:, :1]), embeds], dim=1)
        pst_positions = batch.input_ids.shape[1] - lengths
        embeds[torch.arange(len(texts), device="cuda"), pst_positions] = placeholder
        mask = torch.cat([batch.attention_mask[:, :1] * 0, batch.attention_mask], dim=1)
        mask[torch.arange(len(texts), device="cuda"), pst_positions] = 1
        output = model(inputs_embeds=embeds, attention_mask=mask, use_cache=False)
        query_vectors.append(F.normalize(output.last_hidden_state[:, -1].float(), dim=1).cpu())
    for handle in handles:
        handle.remove()
    tp_queries = torch.cat(query_vectors)
    query_seconds = perf_counter() - query_start
    assert torch.isfinite(tp_queries).all()
    job = os.environ["SLURM_JOB_ID"]
    torch.save({"qids": cached["qids"], "vectors": tp_queries}, ROOT / f"tp4b-queries-{job}.pt")

    # TP-only 完整深度和两个早退深度，随后测试保留完整深度的简单组合。
    for depth, ratio in [(36, 0), (27, 0), (32, 0), (36, 0.4)]:
        runner.forward(ids, ratio, placeholder, exit_layer=depth)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        vectors, traces = [], []
        for index, doc in enumerate(docs):
            vector, trace = runner.forward(doc_ids(doc["text"]), ratio, placeholder,
                                           exit_layer=depth)
            vectors.append(vector.cpu())
            traces.append(trace)
            if (index + 1) % 50 == 0:
                print("PROGRESS", depth, ratio, index + 1, flush=True)
        seconds = perf_counter() - start
        vectors = torch.cat(vectors)
        assert torch.isfinite(vectors).all()
        report = {
            "depth": depth, "removal_ratio": ratio, "tp_blocks": 8, "seed": 42,
            "document_prefix_tokens": 8192, "extra_placeholder_tokens": 1,
            "document_seconds": seconds, "tp_full_query_seconds": query_seconds,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "original_queries": score(cached["vectors"], vectors, docs, queries, gold),
            "tp_full_queries": score(tp_queries, vectors, docs, queries, gold),
            "gpu": torch.cuda.get_device_name(),
        }
        if ratio:
            report["mean_trigger_block"] = sum(t["trigger_block"] for t in traces) / len(traces)
        stem = f"tp4b-depth{depth}-remove{int(ratio * 100)}-{job}"
        (ROOT / f"{stem}.json").write_text(json.dumps(report, indent=2))
        torch.save(vectors, ROOT / f"{stem}-documents.pt")
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
