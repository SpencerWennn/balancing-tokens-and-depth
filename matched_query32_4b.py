import os,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer,AutoModel
from static_prefix_4b import rows,ROOT,MODEL,save

@torch.inference_mode()
def main():
 out=ROOT/f"matched-query32-4b-{os.environ['SLURM_JOB_ID']}";out.mkdir(exist_ok=True)
 docs,queries=rows('corpus.jsonl'),rows('queries.jsonl')
 qids=[q['qid'] for q in queries];dids=[d['doc_id'] for d in docs]
 q36=torch.load(ROOT/'baseline8192-queries-11602855.pt',weights_only=True,map_location='cpu');assert q36['qids']==qids
 cache=ROOT/'static-prefix4b-8k-11736291'
 ds={}
 for name in ['exit32','full_forward']:
  c=torch.load(cache/f'{name}.pt',weights_only=True,map_location='cpu');assert c['doc_ids']==dids and c['qids']==qids;ds[name]=c['vectors']
 di={d:i for i,d in enumerate(dids)};qi={q:i for i,q in enumerate(qids)};rel=torch.zeros(len(qids),len(dids),dtype=torch.bool)
 for r in rows('qrels.jsonl'):rel[qi[r['qid']],di[r['doc_id']]]=True
 assert (rel.sum(1)==1).all();gold=rel.int().argmax(1)
 def score(q,d,name):
  ranks=(torch.argsort(q@d.T,descending=True,stable=True)==gold[:,None]).int().argmax(1)+1
  rec=(ranks<=10).double();ndcg=rec/torch.log2(ranks.double()+1)
  torch.save(dict(qids=qids,ranks=ranks,ndcg=ndcg,recall=rec),out/f'{name}.pt')
  return dict(method=name,ndcg_at_10=ndcg.mean().item(),recall_at_10=rec.mean().item())
 reports=[score(q36['vectors'],ds['full_forward'],'query36_document36'),score(q36['vectors'],ds['exit32'],'query36_document32')]
 assert abs(reports[0]['ndcg_at_10']-.6401814856226236)<1e-10
 assert abs(reports[1]['ndcg_at_10']-.4642702595672654)<1e-10
 print('CACHED_BASELINES_REPRODUCED',reports,flush=True)
 tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,padding_side='left',truncation_side='right')
 model=AutoModel.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.float16,attn_implementation='sdpa').cuda().eval()
 texts=['Instruct: Given a question about a story, retrieve the relevant story that answers the question\nQuery:'+q['text'] for q in queries]
 def batch_forward(texts):
  b=tok(texts,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
  return F.normalize(model(**b,use_cache=False).last_hidden_state[:,-1].float(),dim=-1).cpu(),int(b.attention_mask.sum())
 probe,t=batch_forward(texts[:32]);err=(probe-q36['vectors'][:32]).abs().max().item();cos=F.cosine_similarity(probe,q36['vectors'][:32]).min().item()
 assert err<.001 and cos>.99999,(err,cos)
 b=tok(texts[:2],padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
 full=model(**b,use_cache=False,output_hidden_states=True)
 expected=F.normalize(model.norm(full.hidden_states[32])[:,-1].float(),dim=-1).cpu();del full
 model.layers=model.layers[:32]
 actual,_=batch_forward(texts[:2]);diff=(actual-expected).abs().max().item();assert diff<.001,diff
 save(out/'validation.json',dict(full_query_max_error=err,full_query_min_cosine=cos,exit32_vs_hidden32_max_error=diff,cached_baselines_reproduced=True))
 print('MATCHED_QUERY32_VALIDATION_PASSED',flush=True)
 batch_forward(texts[:32]);torch.cuda.synchronize();start=time.perf_counter();vectors=[];tokens=0
 for i in range(0,len(texts),32):
  v,n=batch_forward(texts[i:i+32]);vectors.append(v);tokens+=n
  if i%1024==0:print('QUERY_PROGRESS',i,flush=True)
 torch.cuda.synchronize();seconds=time.perf_counter()-start;q32=torch.cat(vectors)
 assert tokens==344760 and torch.isfinite(q32).all()
 torch.save(dict(qids=qids,vectors=q32),out/'query32.pt')
 reports.append(score(q32,ds['exit32'],'query32_document32'))
 result=dict(job_id=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),model=MODEL.name,documents=len(docs),queries=len(queries),document_limit=8192,query_limit=512,query_batch_size=32,query32_seconds=seconds,tokens=tokens,document_cache=str(cache),query36_cache='baseline8192-queries-11602855.pt',results=reports)
 save(out/'summary.json',result);print(json.dumps(result),flush=True);print('MATCHED_QUERY32_COMPLETED',flush=True)
if __name__=='__main__':main()
