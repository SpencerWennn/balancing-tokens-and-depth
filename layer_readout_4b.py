"""No-pruning layer-readout diagnostics for the established 4B/8K baseline."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path('/scratch/wen.sit/token-depth')
MODEL = ROOT / 'models/Qwen3-Embedding-4B'
DATA = ROOT / 'data/LongEmbed/narrativeqa'
REVISION = '5cf2132abc99cad020ac570b19d031efec650f2b'


def read_rows(name):
    with (DATA / name).open() as source:
        return [json.loads(line) for line in source]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, records):
    with path.open('w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


@torch.inference_mode()
def collect(out, resume=None):
    docs = read_rows('corpus.jsonl')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True,
                                            padding_side='left', truncation_side='right')
    model = AutoModel.from_pretrained(MODEL, local_files_only=True, torch_dtype=torch.float16,
                                      attn_implementation='sdpa').cuda().eval()
    assert len(model.layers) == 36
    print('GPU:', torch.cuda.get_device_name(), flush=True)
    captured = {}

    def hook_at(index):
        def hook(module, args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            last = hidden[:, -1]
            # 只复制末位状态；不保留整段输入各 token 的隐藏状态。
            captured[index] = (last.float(), F.normalize(model.norm(last).float(), dim=-1))
        return hook

    def attach():
        return [layer.register_forward_hook(hook_at(i)) for i, layer in enumerate(model.layers)]

    def inputs(text):
        return tokenizer(text, truncation=True, max_length=8192, return_tensors='pt').to('cuda')

    def encode(text):
        captured.clear()
        batch = inputs(text)
        result = model(**batch, use_cache=False).last_hidden_state
        actual_final = F.normalize(result[:, -1].float(), dim=-1)[0]
        raw = torch.stack([captured[i][0][0] for i in range(36)])
        vectors = torch.stack([captured[i][1][0] for i in range(36)])
        error = float((vectors[-1] - actual_final).abs().max())
        assert error < 1e-4, ('Final readout hook mismatch', error)
        vectors[-1] = actual_final
        return raw.cpu(), vectors.cpu(), int(batch.attention_mask.sum()), error

    handles = attach()
    raw_probe, vector_probe, _, hook_error = encode(docs[0]['text'])
    for handle in handles:
        handle.remove()
    original_layers = model.layers
    checks = []
    for depth in [21, 27, 32]:
        model.layers = torch.nn.ModuleList(list(original_layers[:depth]))
        expected = F.normalize(model(**inputs(docs[0]['text']), use_cache=False).last_hidden_state[:, -1].float(), dim=-1).cpu()[0]
        error = float((expected - vector_probe[depth-1]).abs().max())
        checks.append({'depth': depth, 'max_absolute_difference': error})
        assert error < 1e-4, ('Actual truncated-forward mismatch', depth, error)
    model.layers = original_layers
    write_json(out / 'validation.json', {'final_hook_max_error': hook_error, 'truncated_forward_checks': checks})
    print('READOUT_EQUIVALENCE_PASSED', json.dumps(checks), flush=True)
    handles = attach()
    raws, embeddings, token_counts = [], [], []
    if resume:
        partial = torch.load(resume, map_location='cpu', weights_only=True)
        assert partial['doc_ids'] == [d['doc_id'] for d in docs[:len(partial['doc_ids'])]]
        raws = list(partial['raw_readouts'].unbind())
        embeddings = list(partial['embeddings'].unbind())
        token_counts = partial['token_counts']
    start_index = len(embeddings)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    max_hook_error = hook_error

    def save_cache(path):
        torch.save({'doc_ids': [d['doc_id'] for d in docs[:len(embeddings)]],
                    'raw_readouts': torch.stack(raws), 'embeddings': torch.stack(embeddings),
                    'token_counts': token_counts, 'model_revision': REVISION}, path)

    for i in range(start_index, len(docs)):
        raw, vector, count, error = encode(docs[i]['text'])
        raws.append(raw)
        embeddings.append(vector)
        token_counts.append(count)
        max_hook_error = max(max_hook_error, error)
        if (i+1) % 25 == 0 or i+1 == len(docs):
            print(f'READOUT_PROGRESS {i+1}/{len(docs)} elapsed_seconds={perf_counter()-started:.2f}', flush=True)
        if (i+1) % 100 == 0:
            save_cache(out / 'readouts.partial.pt')
    torch.cuda.synchronize()
    collection_seconds = perf_counter() - started
    for handle in handles:
        handle.remove()
    save_cache(out / 'readouts.pt')
    write_json(out / 'collection.json', {
        'job_id': os.environ.get('SLURM_JOB_ID'), 'gpu': torch.cuda.get_device_name(),
        'model': MODEL.name, 'revision': REVISION, 'documents': len(docs), 'layers': 36,
        'document_limit': 8192, 'pruning': False, 'tp': False,
        'collection_seconds_instrumented': collection_seconds,
        'timing_note': 'Full-forward collection with 36 readout hooks, CPU copies and checkpoints; not early-exit latency.',
        'resumed_from_document': start_index, 'tokens': sum(token_counts),
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
        'max_final_hook_error': max_hook_error,
        'query_reference_job': '11602855', 'query_layers': 36,
    })
    assert sum(token_counts) == 2888643
    partial_path = out / 'readouts.partial.pt'
    if partial_path.exists():
        partial_path.unlink()
    print('READOUT_COLLECTION_COMPLETED', flush=True)
    return out / 'readouts.pt'


def analyze(cache_path, out):
    from scipy.stats import spearmanr
    docs, queries = read_rows('corpus.jsonl'), read_rows('queries.jsonl')
    cache = torch.load(cache_path, map_location='cpu', weights_only=True)
    assert cache['doc_ids'] == [d['doc_id'] for d in docs]
    vectors, raw = cache['embeddings'], cache['raw_readouts']
    assert vectors.shape == raw.shape == (355, 36, 2560)
    query_cache = torch.load(ROOT / 'baseline8192-queries-11602855.pt', map_location='cpu', weights_only=True)
    assert query_cache['qids'] == [q['qid'] for q in queries]
    qvec = query_cache['vectors']
    official_docs = torch.load(ROOT / 'mteb-audit/passage-embeddings.pt', map_location='cpu', weights_only=True)
    reference = dict(zip(official_docs['raw_text_sha256'], official_docs['vectors']))
    reference_vectors = torch.stack([reference[hashlib.sha256(d['text'].encode()).hexdigest()] for d in docs])
    final_max_error = float((reference_vectors - vectors[:, -1]).abs().max())
    assert final_max_error < 1e-4, ('Mismatch with official full-forward cache', final_max_error)
    doc_index = {d['doc_id']:i for i,d in enumerate(docs)}
    query_index = {q['qid']:i for i,q in enumerate(queries)}
    relevance = torch.zeros((len(queries), len(docs)), dtype=torch.bool)
    for r in read_rows('qrels.jsonl'):
        relevance[query_index[r['qid']], doc_index[r['doc_id']]] = True
    # 当前数据每个问题对应一篇相关故事；显式验证，避免指标公式误用。
    assert (relevance.sum(dim=1) == 1).all()
    gold = relevance.int().argmax(dim=1)
    final_scores = qvec @ vectors[:, -1].T
    final_ranking = torch.argsort(final_scores, descending=True, stable=True)
    final_top = final_ranking[:, :10]
    final_positions = (final_ranking == gold[:, None]).int().argmax(dim=1)+1

    def query_values(positions):
        recall = (positions <= 10).double()
        ndcg = recall / torch.log2(positions.double()+1)
        return ndcg, recall

    final_ndcg, final_recall = query_values(final_positions)
    base = json.loads((ROOT / 'baseline8192-Qwen3-Embedding-4B-11602855.json').read_text())
    assert abs(float(final_ndcg.mean())-base['ndcg_at_10']) < 1e-12
    assert abs(float(final_recall.mean())-base['recall_at_10']) < 1e-12
    norm_raw = F.normalize(raw, dim=-1)
    adj = F.cosine_similarity(vectors[:, 1:], vectors[:, :-1], dim=-1)
    raw_adj = F.cosine_similarity(norm_raw[:, 1:], norm_raw[:, :-1], dim=-1)
    to_final = F.cosine_similarity(vectors, vectors[:, -1:, :], dim=-1)
    raw_to_final = F.cosine_similarity(norm_raw, norm_raw[:, -1:, :], dim=-1)
    per_doc, metric_rows, ndcg_all, recall_all, overlap_all, rank_all = [], [], [], [], [], []
    previous_top = None
    stability = []

    def stats(values, prefix):
        values = values.double()
        return {f'{prefix}_mean':float(values.mean()), f'{prefix}_median':float(values.median()),
                f'{prefix}_p10':float(torch.quantile(values,.1)), f'{prefix}_min':float(values.min())}

    for li in range(36):
        ranking = torch.argsort(qvec @ vectors[:, li].T, descending=True, stable=True)
        positions = (ranking == gold[:, None]).int().argmax(dim=1)+1
        ndcg, recall = query_values(positions)
        top = ranking[:, :10]
        overlap = (top[:, :, None] == final_top[:, None, :]).any(dim=2).double().mean(dim=1)
        previous_overlap = None if previous_top is None else (top[:, :, None] == previous_top[:, None, :]).any(dim=2).double().mean(dim=1)
        row = {'layer':li+1, 'query_layers':36, 'ndcg_at_10':float(ndcg.mean()),
               'recall_at_10':float(recall.mean()),
               'ndcg_delta_vs_final_pp':100*float((ndcg-final_ndcg).mean()),
               'recall_delta_vs_final_pp':100*float((recall-final_recall).mean()),
               'top10_overlap_with_final_mean':float(overlap.mean()),
               'top10_overlap_with_previous_mean':None if previous_overlap is None else float(previous_overlap.mean()),
               'queries_losing_ndcg_vs_final':int((ndcg < final_ndcg-1e-12).sum()),
               'queries_gaining_ndcg_vs_final':int((ndcg > final_ndcg+1e-12).sum()),
               **stats(to_final[:,li],'cosine_to_final'),
               **stats(raw_to_final[:,li],'raw_cosine_to_final')}
        row.update({f'adjacent_cosine_{s}':None for s in ['mean','median','p10','min']} if li==0 else stats(adj[:,li-1],'adjacent_cosine'))
        row.update({'raw_adjacent_cosine_mean':None if li==0 else float(raw_adj[:,li-1].mean())})
        metric_rows.append(row)
        ndcg_all.append(ndcg.numpy());recall_all.append(recall.numpy())
        overlap_all.append(overlap.numpy());rank_all.append(positions.numpy())
        for di,d in enumerate(docs):
            per_doc.append({'doc_id':d['doc_id'],'layer':li+1,'input_tokens':cache['token_counts'][di],
                            'adjacent_cosine':None if li==0 else float(adj[di,li-1]),
                            'cosine_to_final':float(to_final[di,li]),
                            'raw_adjacent_cosine':None if li==0 else float(raw_adj[di,li-1]),
                            'raw_cosine_to_final':float(raw_to_final[di,li])})
        if li:
            # 按相关故事的稳定程度分组；每层整库均在同一深度，不能解释为单文档因果效应。
            for threshold in [0.95,0.98,0.99,0.995,0.999]:
                stable_docs = adj[:,li-1] >= threshold
                query_subset = stable_docs[gold]
                count = int(query_subset.sum())
                stability.append({'layer':li+1,'adjacent_cosine_threshold':threshold,
                                  'stable_documents':int(stable_docs.sum()),'queries_with_stable_relevant_document':count,
                                  'ndcg_at_10_for_subset':None if not count else float(ndcg[query_subset].mean()),
                                  'final_ndcg_at_10_for_same_subset':None if not count else float(final_ndcg[query_subset].mean()),
                                  'queries_with_ndcg_loss_in_subset':int(((ndcg < final_ndcg-1e-12)&query_subset).sum()),
                                  'mean_cosine_to_final_for_stable_docs':None if not stable_docs.any() else float(to_final[stable_docs,li].mean())})
        previous_top = top
        print(f'LAYER_METRICS {li+1}: ndcg_at_10={float(ndcg.mean()):.9f} recall_at_10={float(recall.mean()):.9f} adjacent_cosine={row["adjacent_cosine_mean"]}', flush=True)
    write_csv(out/'layer_metrics.csv', metric_rows)
    write_csv(out/'document_similarities.csv',per_doc)
    write_csv(out/'stability_diagnostics.csv',stability)
    write_json(out/'layer_metrics.json',metric_rows)
    np.savez_compressed(out/'per_query_metrics.npz', qids=np.array([q['qid'] for q in queries]),
                        relevant_doc_ids=np.array([docs[i]['doc_id'] for i in gold]),
                        ndcg_at_10=np.stack(ndcg_all),recall_at_10=np.stack(recall_all),
                        relevant_rank=np.stack(rank_all),top10_overlap_with_final=np.stack(overlap_all))
    correlations = []
    for start_layer in [2,25]:
        selected = metric_rows[start_layer-1:]
        for name in ['adjacent_cosine_mean','cosine_to_final_mean']:
            stat = spearmanr([r[name] for r in selected], [r['ndcg_at_10'] for r in selected])
            correlations.append({'start_layer':start_layer,'end_layer':36,'signal':name,
                                 'spearman_with_layer_ndcg':None if not np.isfinite(stat.statistic) else float(stat.statistic)})
    report = {'job_id':os.environ.get('SLURM_JOB_ID'),'documents':355,'queries':10449,
              'document_limit':8192,'query_reference_job':'11602855','query_layers':36,
              'no_pruning':True,'no_tp':True,'final_cache_max_absolute_difference':final_max_error,
              'final_ndcg_at_10':float(final_ndcg.mean()),'final_recall_at_10':float(final_recall.mean()),
              'final_baseline_check_passed':True,'descriptive_layer_correlations':correlations,
              'notes':['Layer 1 has no adjacent-layer score; embedding-input layer 0 is not evaluated.',
                       'Main cosine scores compare embeddings after the same final RMSNorm and L2 normalization; raw readout cosine is also supplied.',
                       'Every layer evaluation uses a uniform-depth document corpus and the same full-depth queries; no mixed-depth dynamic policy has been evaluated.',
                       'Subset metrics group queries by their relevant story; all candidate vectors also change with depth, so this is association rather than document-local causality.',
                       'Similarity thresholds are descriptive probes, not calibrated safety guarantees.',
                       'Across-layer correlations are descriptive and confounded by layer depth.',
                       'Collection timing includes instrumentation and is not a fixed/dynamic early-exit latency benchmark.']}
    write_json(out/'analysis_summary.json',report)
    print('FINAL_BASELINE_CHECK_PASSED',final_max_error,flush=True)
    print('LAYER_READOUT_ANALYSIS_COMPLETED',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--analyze-only',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    out=args.out or ROOT/f'readout4b-8k-{os.environ["SLURM_JOB_ID"]}'
    out.mkdir(parents=True,exist_ok=True)
    cache=args.analyze_only or collect(out,args.resume)
    analyze(cache,out)


if __name__=='__main__':
    main()
