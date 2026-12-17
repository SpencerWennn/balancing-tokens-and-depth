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


class JointFastE:
    def __init__(self, model, special_ids):
        self.model = model
        self.special_ids = special_ids

    @torch.inference_mode()
    def forward(self, ids, ratio, placeholder=None, tp_blocks=8, exit_layer=None, freeze_depth=36, signal_freeze=False):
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
        for index, layer in enumerate(model.layers[:freeze_depth]):
            if signal_freeze and not ratio and index >= 8:
                alignment = F.cosine_similarity(hidden[:, -1].float(), hidden[:, :-1].float().mean(dim=1)).item()
                if alignment >= 0.60 or index == depth - 1:
                    freeze_depth = index
                    trace.update(trigger_block=index+1, prefix_depth=index, alignment=alignment,
                                 fallback=alignment < 0.60, original_prefix=ids.shape[1]-1,
                                 retained_prefix=ids.shape[1]-1)
                    break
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
                    if signal_freeze:
                        freeze_depth = index
                        trace.update(prefix_depth=index, fallback=alignment < 0.60)
                        break
            trace["layer_lengths"].append(hidden.shape[1])
            hidden = layer(
                hidden, attention_mask=None, position_ids=positions,
                position_embeddings=rotary, cache_position=positions[0],
                use_cache=False,
            )[0]
        trace.setdefault('prefix_depth', freeze_depth)
        trace.setdefault('original_prefix', ids.shape[1]-1)
        trace.setdefault('retained_prefix', hidden.shape[1]-1)
        m = model
        prefix, readout = hidden[:, :-1], hidden[:, -1:]
        del hidden
        for layer in m.layers[freeze_depth:36]:
            # prefix 原始状态保持不变；每层仍用本层参数重新生成 K/V。
            normed = layer.input_layernorm(torch.cat([prefix, readout], dim=1))
            attn = layer.self_attn
            hd = attn.head_dim
            query = attn.q_norm(attn.q_proj(normed[:, -1:]).view(1, 1, -1, hd)).transpose(1, 2)
            key = attn.k_norm(attn.k_proj(normed).view(1, -1, m.config.num_key_value_heads, hd)).transpose(1, 2)
            value = attn.v_proj(normed).view(1, -1, m.config.num_key_value_heads, hd).transpose(1, 2)
            cos, sin = rotary
            query, _ = apply_rotary_pos_emb(query, query, cos[:, -1:], sin[:, -1:])
            _, key = apply_rotary_pos_emb(key, key, cos, sin)
            key = repeat_kv(key, attn.num_key_value_groups)
            value = repeat_kv(value, attn.num_key_value_groups)
            # readout 在最后一个位置，允许读取全部 prefix 及其自身。
            attended = F.scaled_dot_product_attention(query, key, value,
                attn_mask=None, dropout_p=0.0, is_causal=False, scale=attn.scaling)
            attended = attended.transpose(1, 2).contiguous().reshape(1, 1, -1)
            readout = readout + attn.o_proj(attended)
            readout = readout + layer.mlp(layer.post_attention_layernorm(readout))
        return F.normalize(m.norm(readout)[:, -1].float(), dim=-1), trace

from faste_4b import FastE

def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))

@torch.inference_mode()
def main():
    out = ROOT / f"freeze-depth-sweep-{os.environ['SLURM_JOB_ID']}"
    out.mkdir(exist_ok=True)
    docs, queries = rows('corpus.jsonl'), rows('queries.jsonl')
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True,
        padding_side='left', truncation_side='right')
    model = AutoModel.from_pretrained(MODEL, local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    runner = JointFastE(model, tok.all_special_ids)
    reference = FastE(model, tok.all_special_ids)
    assert len(model.layers) == 36
    print('GPU:', torch.cuda.get_device_name(), flush=True)

    def tokenize(text):
        return tok(text, max_length=8192, truncation=True, return_tensors='pt').input_ids.cuda()

    def standard(ids, depth=36):
        original = model.layers
        try:
            if depth != 36:
                model.layers = torch.nn.ModuleList(list(original[:depth]))
            return F.normalize(model(ids, use_cache=False).last_hidden_state[:, -1].float(), dim=-1)
        finally:
            model.layers = original

    checks = []
    for text in ['A short consistency check.', docs[0]['text']]:
        ids = tokenize(text)
        expected = standard(ids)
        for depth in [36, 35]:
            actual, _ = runner.forward(ids, 0.0, freeze_depth=depth)
            error = float((actual-expected).abs().max())
            cosine = float(F.cosine_similarity(actual, expected))
            assert error < 0.001 and cosine > 0.99999
            checks.append(dict(tokens=ids.shape[1], freeze_depth=depth, max_error=error, cosine=cosine))
        _, old_trace = reference.forward(ids, 0.4)
        actual, trace = runner.forward(ids, 0.0, signal_freeze=True)
        assert trace['trigger_block'] == old_trace['trigger_block']
        assert trace['retained_prefix'] == ids.shape[1]-1
        fixed, _ = runner.forward(ids, 0.0, freeze_depth=trace['prefix_depth'])
        assert torch.equal(actual, fixed) and torch.isfinite(actual).all()
        checks.append(dict(tokens=ids.shape[1], signal_trace=trace, fixed_equivalence=True))
    for text in ['A short consistency check.', docs[0]['text']]:
        ids = tokenize(text)
        expected, reference_trace = reference.forward(ids, 0.4)
        actual, trace = runner.forward(ids, 0.4, freeze_depth=36)
        assert torch.allclose(expected, actual, atol=0.001, rtol=0)
        actual, trace = runner.forward(ids, 0.4, signal_freeze=True)
        assert torch.isfinite(actual).all()
        assert trace['trigger_block'] == reference_trace['trigger_block']
        assert trace['retained_prefix'] == reference_trace['retained_prefix']
        checks.append(dict(tokens=ids.shape[1], pruning_signal_trace=trace))
    save(out / 'validation.json', checks)
    print('SIGNAL_FREEZE_VALIDATION_PASSED', json.dumps(checks), flush=True)

    cached = torch.load(ROOT / 'baseline8192-queries-11602855.pt', map_location='cpu', weights_only=True)
    assert cached['qids'] == [q['qid'] for q in queries]
    qvec = cached['vectors']
    didx = {d['doc_id']: i for i, d in enumerate(docs)}
    qidx = {q['qid']: i for i, q in enumerate(queries)}
    relevance = torch.zeros((len(queries), len(docs)), dtype=torch.bool)
    for r in rows('qrels.jsonl'):
        relevance[qidx[r['qid']], didx[r['doc_id']]] = True
    assert (relevance.sum(dim=1) == 1).all()
    gold = relevance.int().argmax(dim=1)
    reports = []
    settings = [('signal_noprune', 0.0, 36, True), ('signal_faste40', 0.4, 36, True),
                ('prefix18_noprune', 0.0, 18, False), ('prefix18_faste40', 0.4, 18, False),
                ('prefix22_noprune', 0.0, 22, False), ('prefix22_faste40', 0.4, 22, False)]
    for method, ratio, fixed_depth, signal in settings:
        traces = []
        def encode(ids):
            vector, trace = runner.forward(ids, ratio, freeze_depth=fixed_depth, signal_freeze=signal)
            if not ratio:
                assert trace['retained_prefix'] == ids.shape[1]-1
            else:
                assert trace['trigger_block'] is not None
                assert trace['retained_prefix'] == max(1, round(0.6*(ids.shape[1]-1)))
            traces.append(trace)
            return vector
        encode(tokenize(docs[0]['text']))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        vectors, counts = [], []
        for i, doc in enumerate(docs):
            ids = tokenize(doc['text'])
            vectors.append(encode(ids).cpu())
            counts.append(ids.shape[1])
            if (i+1) % 50 == 0:
                print('DOCUMENT_PROGRESS', method, i+1, flush=True)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        vectors = torch.cat(vectors)
        assert torch.isfinite(vectors).all() and sum(counts) == 2888643
        ranking = torch.argsort(qvec @ vectors.T, descending=True, stable=True)
        rank = (ranking == gold[:, None]).int().argmax(dim=1)+1
        recall = (rank <= 10).double()
        ndcg = recall / torch.log2(rank.double()+1)
        report = dict(method=method, model=MODEL.name, document_limit=8192,
            documents=len(docs), queries=len(queries), query_layers=36,
            query_reference_job='11602855', document_batch_size=1,
            prefix_depth_counts={str(d): sum(t['prefix_depth']==d for t in traces[1:]) for d in sorted(set(t['prefix_depth'] for t in traces[1:]))},
            readout_depth=36, removal_ratio=ratio, signal_freeze=signal,
            document_seconds=seconds, tokens=sum(counts), peak_allocated_bytes=peak,
            gpu=torch.cuda.get_device_name(), ndcg_at_10=float(ndcg.mean()),
            recall_at_10=float(recall.mean()),
            timing_note='Includes tokenization, document forward and CPU vector transfer; excludes loading, warmup, validation, retrieval scoring and file writes.')
        torch.save(dict(doc_ids=[d['doc_id'] for d in docs], vectors=vectors,
                        qids=cached['qids'], relevant_ranks=rank), out / f'{method}.pt')
        save(out / f'{method}.json', report)
        save(out / f'{method}-traces.json', traces[1:])
        reports.append(report)
        print('RESULT', json.dumps(report), flush=True)
    save(out / 'summary.json', reports)
    print('SIGNAL_FREEZE_EXPERIMENT_COMPLETED', flush=True)


if __name__ == '__main__':
    main()
