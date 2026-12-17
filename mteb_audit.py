"""Official MTEB NarrativeQA audit with the existing baseline input policy."""
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import sys
from pathlib import Path
from time import perf_counter

import mteb
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path('/scratch/wen.sit/token-depth')
OUT = ROOT / 'mteb-audit'
OUT.mkdir(exist_ok=True)
INSTRUCTION = 'Given a question about a story, retrieve the relevant story that answers the question'


def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + '\n')


def rows(name):
    with (ROOT / 'data/LongEmbed/narrativeqa' / name).open() as source:
        return [json.loads(x) for x in source]


def get_task():
    return mteb.get_tasks(tasks=['LEMBNarrativeQARetrieval'])[0]


def encoder_meta():
    meta = {k: None for k, v in mteb.ModelMeta.model_fields.items() if v.is_required()}
    meta.update(name='local/Qwen3-Embedding-4B-8192-prefix-audit',
                revision='5cf2132abc99cad020ac570b19d031efec650f2b',
                languages=['eng-Latn'], framework=['PyTorch'],
                max_tokens=8192, embed_dim=2560, similarity_fn_name='dot', use_instructions=True)
    return mteb.ModelMeta(**meta)


def audit_data(task):
    task.load_data()
    corpus, queries, qrels = task.corpus['test'], task.queries['test'], task.relevant_docs['test']
    local_corpus = {x['doc_id']: {'text': x['text']} for x in rows('corpus.jsonl')}
    local_queries = {x['qid']: x['text'] for x in rows('queries.jsonl')}
    local_qrels = {}
    for x in rows('qrels.jsonl'):
        local_qrels.setdefault(x['qid'], {})[x['doc_id']] = 1
    report = {
        'task': task.metadata.name,
        'mteb_version': importlib.metadata.version('mteb'),
        'official_dataset': task.metadata.dataset,
        'local_dataset_revision': '10039a580487dacecf79db69166e17ace3ede392',
        'corpus_count': len(corpus), 'query_count': len(queries), 'qrels_count': len(qrels),
        'corpus_identical_by_id_and_text': corpus == local_corpus,
        'queries_identical_by_id_and_text': queries == local_queries,
        'qrels_identical_by_id_and_relevance': qrels == local_qrels,
        'corpus_order_identical': list(corpus) == list(local_corpus),
        'query_order_identical': list(queries) == list(local_queries),
    }
    write('data-audit.json', report)
    print('DATA_AUDIT', json.dumps(report), flush=True)
    assert all(report[k] for k in ['corpus_identical_by_id_and_text', 'queries_identical_by_id_and_text', 'qrels_identical_by_id_and_relevance']), 'Official and local data differ; inspect before encoding.'
    return corpus, queries, qrels


class BaselineEncoder:
    def __init__(self, corpus, queries):
        model_path = ROOT / 'models/Qwen3-Embedding-4B'
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side='left', truncation_side='right')
        self.model = AutoModel.from_pretrained(model_path, local_files_only=True, torch_dtype=torch.float16, attn_implementation='sdpa').cuda().eval()
        self.corpus = corpus
        self.queries = queries
        self.original_documents = {x['text'].strip(): x['text'] for x in corpus.values()}
        assert len(self.original_documents) == len(corpus)
        self.recorded = {'query': {}, 'passage': {}}
        self.query_text_sequence = []
        self.query_vector_sequence = []
        self.cost = {}
        self.mteb_model_meta = encoder_meta()
        print('GPU:', torch.cuda.get_device_name(), flush=True)
        # 与原基线相同的长输入预热。
        probe = next(x['text'] for x in corpus.values() if len(x['text']) > 100000)
        self.encode([{'text': probe}], prompt_type='passage', warmup=True)

    @torch.inference_mode()
    def encode(self, sentences, *, prompt_type=None, **kwargs):
        kind = getattr(prompt_type, 'value', prompt_type)
        assert kind in ['query', 'passage'], kind
        raw = [x['text'] if isinstance(x, dict) else x for x in sentences]
        if kind == 'passage':
            # 官方适配器会 strip；恢复原文，保证与已有基线的 tokenizer 输入逐字相同。
            raw = [self.original_documents[x.strip()] for x in raw]
        texts = [f'Instruct: {INSTRUCTION}\nQuery:{x}' for x in raw] if kind == 'query' else raw
        limit, batch = (512, 32) if kind == 'query' else (8192, 1)
        vectors = []
        count = 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for i in range(0, len(texts), batch):
            inputs = self.tokenizer(texts[i:i+batch], padding=True, truncation=True, max_length=limit, return_tensors='pt')
            count += int(inputs.attention_mask.sum())
            output = self.model(**inputs.to('cuda'), use_cache=False).last_hidden_state
            vectors.append(torch.nn.functional.normalize(output[:, -1].float(), dim=1).cpu())
            if i % (50 if kind == 'passage' else 2048) == 0:
                print(f'Encoding {kind}: {min(i+batch, len(texts))}/{len(texts)}', flush=True)
        result = torch.cat(vectors)
        torch.cuda.synchronize()
        cost = {'seconds': perf_counter()-start, 'tokens': count, 'count': len(texts), 'peak_allocated_bytes': torch.cuda.max_memory_allocated()}
        print(f'ENCODING_COMPLETED {kind}:', json.dumps(cost), flush=True)
        if not kwargs.get('warmup'):
            self.cost[kind] = cost
            if kind == 'query':
                self.query_text_sequence.extend(raw)
                self.query_vector_sequence.append(result)
            for text, vector in zip(raw, result):
                key = hashlib.sha256(text.encode()).hexdigest()
                if kind == 'passage' and key in self.recorded[kind]:
                    assert torch.allclose(self.recorded[kind][key], vector, atol=1e-4)
                self.recorded[kind][key] = vector
            torch.save({'raw_text_sha256': [hashlib.sha256(x.encode()).hexdigest() for x in raw], 'vectors': result}, OUT / f'{kind}-embeddings.pt')
            write('encoding-cost.json', self.cost)
        return result

    def similarity(self, a, b):
        # 与原基线一致：已 L2 归一化的 float32 CPU 向量做点积。
        return a @ b.T


def custom_metrics(model, corpus, queries, qrels):
    dids = [x['doc_id'] for x in rows('corpus.jsonl')]
    qids = [x['qid'] for x in rows('queries.jsonl')]
    def get(kind, text):
        return model.recorded[kind][hashlib.sha256(text.encode()).hexdigest()]
    dv = torch.stack([get('passage', corpus[d]['text']) for d in dids])
    assert model.query_text_sequence == list(queries.values())
    encoded_queries = dict(zip(queries, torch.cat(model.query_vector_sequence)))
    qv = torch.stack([encoded_queries[q] for q in qids])
    ranking = torch.argsort(qv @ dv.T, descending=True, stable=True)[:, :10]
    ndcg = recall = 0.0
    for qid, idx in zip(qids, ranking.tolist()):
        gold = {d for d, r in qrels[qid].items() if r > 0}
        hits = [dids[i] in gold for i in idx]
        recall += sum(hits)/len(gold)
        ideal = sum(1/math.log2(i+2) for i in range(min(10, len(gold))))
        ndcg += sum(hit/math.log2(i+2) for i, hit in enumerate(hits))/ideal
    old_queries = torch.load(ROOT / 'baseline8192-queries-11602855.pt', map_location='cpu', weights_only=True)
    assert old_queries['qids'] == qids
    return {
        'ndcg_at_10': ndcg/len(qids), 'recall_at_10': recall/len(qids),
        'max_query_vector_difference_vs_original': float((qv-old_queries['vectors']).abs().max()),
        'mean_query_vector_cosine_vs_original': float(torch.nn.functional.cosine_similarity(qv, old_queries['vectors']).mean()),
    }


def main():
    logging.basicConfig(level=logging.INFO)
    encoder_meta()
    write('runtime-versions.json', {p: importlib.metadata.version(p) for p in ['mteb', 'datasets', 'torch', 'transformers', 'sentence-transformers', 'pytrec-eval-terrier']})
    task = get_task()
    corpus, queries, qrels = audit_data(task)
    if '--prepare' in sys.argv:
        print('MTEB_DATA_PREPARATION_PASSED', flush=True)
        return
    encoder = BaselineEncoder(corpus, queries)
    results = mteb.MTEB(tasks=[task]).run(
        encoder, output_folder=str(OUT / 'official-results'),
        overwrite_results=True, encode_kwargs={'batch_size': 32},
        save_predictions=True,
    )
    custom = custom_metrics(encoder, corpus, queries, qrels)
    official = [r.model_dump() for r in results]
    write('official-results-copy.json', official)
    old = json.loads((ROOT / 'baseline8192-Qwen3-Embedding-4B-11602855.json').read_text())
    report = {
        'job_id': os.environ.get('SLURM_JOB_ID'),
        'mteb_version': importlib.metadata.version('mteb'),
        'document_limit': 8192, 'query_limit': 512, 'query_instruction': INSTRUCTION,
        'query_template': 'Instruct: {instruction}\nQuery:{query}',
        'gpu': torch.cuda.get_device_name(), 'custom_metrics_on_official_run_embeddings': custom,
        'original_baseline': {k: old[k] for k in ['ndcg_at_10', 'recall_at_10', 'document_encoding', 'query_encoding']},
        'official_results': official, 'encoding_cost': encoder.cost,
    }
    score = official[0]['scores']['test'][0]
    report['official_matches_custom_at_reported_precision'] = all(
        score[k] == round(custom[k], 5) for k in ['ndcg_at_10', 'recall_at_10'])
    write('comparison.json', report)
    print('AUDIT_COMPARISON', json.dumps(report, indent=2), flush=True)
    print('MTEB_BASELINE_AUDIT_COMPLETED', flush=True)


if __name__ == '__main__':
    main()
