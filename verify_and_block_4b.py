"""Repeated timing and causal prefix-access ablation. Run only in a GPU allocation."""
import hashlib
import inspect
import json
import os
import statistics
from time import perf_counter
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
import static_prefix_4b as sp
from joint_faste_static_4b import JointFastE
from faste_4b import FastE

# 派生独立实现，不修改原始脚本。屏蔽 prefix 的 attention logits，保留 self。
source = inspect.getsource(sp.StaticPrefix)
assert source.count('attn_mask=None, dropout_p=0.0') == 1
source = source.replace('class StaticPrefix:', 'class BlockedPrefix:').replace(
    'attn_mask=None, dropout_p=0.0',
    'attn_mask=(torch.arange(key.shape[-2], device=key.device) == key.shape[-2]-1).view(1,1,1,-1), dropout_p=0.0')
namespace = dict(vars(sp))
exec(source, namespace)
BlockedPrefix = namespace['BlockedPrefix']

@torch.inference_mode()
def main():
    root = sp.ROOT
    out = root / ('verify-block4b-' + os.environ['SLURM_JOB_ID'])
    out.mkdir(exist_ok=False)
    docs, queries = sp.rows('corpus.jsonl'), sp.rows('queries.jsonl')
    assert len(docs) == 355 and len(queries) == 10449
    tok = AutoTokenizer.from_pretrained(sp.MODEL, local_files_only=True, padding_side='left', truncation_side='right')
    model = AutoModel.from_pretrained(sp.MODEL, local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
    assert len(model.layers) == 36
    static, blocked = sp.StaticPrefix(model), BlockedPrefix(model)
    faste, joint = FastE(model, tok.all_special_ids), JointFastE(model, tok.all_special_ids)
    def ids(text):
        return tok(text, max_length=8192, truncation=True, return_tensors='pt').input_ids.cuda()
    def full(x):
        return F.normalize(model(x, use_cache=False).last_hidden_state[:, -1].float(), dim=-1)
    methods = {'full_forward': full, 'faste40': lambda x: faste.forward(x, 0.4)[0],
        'faste40_prefix32': lambda x: joint.forward(x, 0.4, freeze_depth=32)[0],
        'prefix32_access': lambda x: static.forward(x, 32, 36),
        'prefix32_blocked': lambda x: blocked.forward(x, 32, 36)}
    checks = []
    for text in ['A short consistency check.', docs[0]['text']]:
        x = ids(text)
        expected = full(x)
        for depth in [35, 36]:
            actual = static.forward(x, depth, 36)
            error = float((actual-expected).abs().max())
            assert error < 0.001 and float(F.cosine_similarity(actual, expected)) > 0.99999
        assert torch.equal(blocked.forward(x, 36, 36), static.forward(x, 36, 36))
        # 独立验证：仅 self 的 attention 等于 self value；以此核对屏蔽版本。
        original = F.scaled_dot_product_attention
        def self_value(q, k, v, **kwargs):
            assert q.shape[-2] == 1 and kwargs['is_causal'] is False
            return v[:, :, -1:, :]
        normal = static.forward(x, 32, 36)
        masked = blocked.forward(x, 32, 36)
        calls = [0]
        def checked_self(q, k, v, **kwargs):
            if q.shape[-2] == 1 and kwargs.get('is_causal') is False:
                calls[0] += 1
                return self_value(q, k, v, **kwargs)
            return original(q, k, v, **kwargs)
        try:
            F.scaled_dot_product_attention = checked_self
            independent = static.forward(x, 32, 36)
        finally:
            F.scaled_dot_product_attention = original
        error = float((masked-independent).abs().max())
        assert calls[0] == 4 and error < 0.001
        assert torch.isfinite(masked).all() and not torch.equal(masked, normal)
        assert torch.allclose(joint.forward(x, .4, freeze_depth=36)[0], faste.forward(x, .4)[0], atol=.001)
        checks.append({'tokens': x.shape[1], 'blocked_vs_self_value_max_error': error})
    sp.save(out/'validation.json', checks)
    print('VERIFY_BLOCK_VALIDATION_PASSED', checks, flush=True)
    cached = torch.load(root/'baseline8192-queries-11602855.pt', map_location='cpu', weights_only=True)
    assert cached['qids'] == [q['qid'] for q in queries]
    qvec = cached['vectors'].float()
    di = {d['doc_id']: i for i,d in enumerate(docs)}
    qi = {q['qid']: i for i,q in enumerate(queries)}
    rel = torch.zeros((len(queries), len(docs)), dtype=torch.bool)
    for r in sp.rows('qrels.jsonl'):
        rel[qi[r['qid']], di[r['doc_id']]] = True
    assert (rel.sum(1) == 1).all()
    gold = rel.int().argmax(1)
    metadata = {'gpu': torch.cuda.get_device_name(), 'node': os.environ.get('SLURMD_NODENAME'),
        'torch': torch.__version__, 'documents': len(docs), 'queries': len(queries),
        'document_limit': 8192, 'query_layers': 36, 'dtype': 'float16',
        'timing_scope': 'tokenization, H2D, forward, normalization, D2H; excludes loading, warmup, scoring, saves',
        'script_sha256': hashlib.sha256(open(__file__, 'rb').read()).hexdigest()}
    sp.save(out/'metadata.json', metadata)
    print('METADATA', json.dumps(metadata), flush=True)
    orders = [['full_forward','faste40','faste40_prefix32'],
              ['faste40','faste40_prefix32','full_forward'],
              ['faste40_prefix32','full_forward','faste40']]
    schedule = [(r+1,m) for r,order in enumerate(orders) for m in order]
    schedule += [(1,'prefix32_access'), (1,'prefix32_blocked')]
    reports = []
    for repeat, name in schedule:
        fn = methods[name]
        fn(ids(docs[0]['text']))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        vectors, tokens = [], 0
        start = perf_counter()
        for i,d in enumerate(docs):
            x = ids(d['text'])
            tokens += x.shape[1]
            vectors.append(fn(x).cpu())
            if (i+1)%50 == 0:
                print('PROGRESS', name, repeat, i+1, flush=True)
        torch.cuda.synchronize()
        seconds = perf_counter()-start
        peak = torch.cuda.max_memory_allocated()
        vectors = torch.cat(vectors)
        assert tokens == 2888643 and torch.isfinite(vectors).all()
        ranking = torch.argsort(qvec @ vectors.T, descending=True, stable=True)
        ranks = (ranking == gold[:,None]).int().argmax(1)+1
        recall = (ranks <= 10).double()
        ndcg = recall / torch.log2(ranks.double()+1)
        report = dict(method=name, repeat=repeat, document_seconds=seconds,
            ndcg_at_10=float(ndcg.mean()), recall_at_10=float(recall.mean()),
            tokens=tokens, peak_allocated_bytes=peak)
        tag = name+'-r'+str(repeat)
        torch.save({'vectors':vectors,'doc_ids':list(di),'qids':cached['qids'],
            'relevant_ranks':ranks,'ndcg':ndcg,'recall':recall},out/(tag+'.pt'))
        sp.save(out/(tag+'.json'),report)
        reports.append(report)
        sp.save(out/'results.json',reports)
        print('RESULT',json.dumps(report),flush=True)
    summary = {}
    for name in orders[0]:
        subset = [r for r in reports if r['method']==name]
        times = [r['document_seconds'] for r in subset]
        summary[name] = dict(median_seconds=statistics.median(times), min_seconds=min(times), max_seconds=max(times))
    sp.save(out/'timing_summary.json',summary)
    print('VERIFY_BLOCK_EXPERIMENT_COMPLETED',json.dumps(summary),flush=True)

if __name__ == '__main__':
    main()
