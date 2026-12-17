"""Freeze prefix updates after layer 32; continue readout through layer 36."""
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

ROOT = Path('/scratch/wen.sit/token-depth')
MODEL = ROOT / 'models/Qwen3-Embedding-4B'
DATA = ROOT / 'data/LongEmbed/narrativeqa'


def rows(name):
    with (DATA / name).open() as f:
        return [json.loads(line) for line in f]


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


class StaticPrefix:
    def __init__(self, model):
        self.model = model

    @torch.inference_mode()
    def forward(self, ids, prefix_depth=32, readout_depth=36):
        m = self.model
        hidden = m.embed_tokens(ids)
        positions = torch.arange(ids.shape[1], device=ids.device)[None]
        rotary = m.rotary_emb(hidden, positions)
        for layer in m.layers[:prefix_depth]:
            hidden = layer(hidden, attention_mask=None, position_ids=positions,
                           position_embeddings=rotary, cache_position=positions[0],
                           use_cache=False)[0]
        prefix, readout = hidden[:, :-1], hidden[:, -1:]
        del hidden
        for layer in m.layers[prefix_depth:readout_depth]:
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
        return F.normalize(m.norm(readout)[:, -1].float(), dim=-1)


@torch.inference_mode()
def main():
    out = ROOT / f"static-prefix4b-8k-{os.environ['SLURM_JOB_ID']}"
    out.mkdir(exist_ok=True)
    docs, queries = rows('corpus.jsonl'), rows('queries.jsonl')
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True,
        padding_side='left', truncation_side='right')
    model = AutoModel.from_pretrained(MODEL, local_files_only=True,
        torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    runner = StaticPrefix(model)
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
    for text in ['A short model consistency check.', docs[0]['text']]:
        ids = tokenize(text)
        expected = standard(ids)
        # prefix 停在 35 层时，最终 readout 不依赖第 36 层 prefix 的输出。
        for depth in [35, 36]:
            actual = runner.forward(ids, depth, 36)
            error = float((actual - expected).abs().max())
            cosine = float(F.cosine_similarity(actual, expected))
            check = dict(tokens=ids.shape[1], prefix_depth=depth,
                         max_absolute_error=error, cosine=cosine)
            checks.append(check)
            print('FORWARD_CHECK', json.dumps(check), flush=True)
            assert error < 0.001 and cosine > 0.99999, check
        a, b = standard(ids, 32), runner.forward(ids, 32, 32)
        assert float((a-b).abs().max()) < 0.001
        static = runner.forward(ids, 32, 36)
        assert torch.isfinite(static).all()
    save(out / 'validation.json', checks)
    print('STATIC_PREFIX_VALIDATION_PASSED', flush=True)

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
    for method in ['full_forward', 'exit32', 'static_prefix32_readout36']:
        def encode(ids):
            if method == 'full_forward':
                return standard(ids)
            if method == 'exit32':
                return standard(ids, 32)
            return runner.forward(ids, 32, 36)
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
            prefix_depth=32 if method != 'full_forward' else 36,
            readout_depth=32 if method == 'exit32' else 36,
            document_seconds=seconds, tokens=sum(counts), peak_allocated_bytes=peak,
            gpu=torch.cuda.get_device_name(), ndcg_at_10=float(ndcg.mean()),
            recall_at_10=float(recall.mean()),
            timing_note='Includes tokenization, document forward and CPU vector transfer; excludes loading, warmup, validation, retrieval scoring and file writes.')
        torch.save(dict(doc_ids=[d['doc_id'] for d in docs], vectors=vectors,
                        qids=cached['qids'], relevant_ranks=rank), out / f'{method}.pt')
        save(out / f'{method}.json', report)
        reports.append(report)
        print('RESULT', json.dumps(report), flush=True)
    assert abs(reports[0]['ndcg_at_10'] - 0.6401814856226279) < 1e-10
    assert abs(reports[1]['ndcg_at_10'] - 0.4642702595672627) < 1e-10
    save(out / 'summary.json', reports)
    print('STATIC_PREFIX_EXPERIMENT_COMPLETED', flush=True)


if __name__ == '__main__':
    main()
