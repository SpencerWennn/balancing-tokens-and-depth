import json
from pathlib import Path
from transformers import AutoTokenizer
r=Path("/scratch/wen.sit/token-depth")
t=AutoTokenizer.from_pretrained(r/"models/Qwen3-Embedding-0.6B",local_files_only=True)
instruction="Given a question about a story, retrieve the relevant story that answers the question"
def stats(name, limits, query=False):
    lengths=[]
    with (r/"data/LongEmbed/narrativeqa"/name).open() as f:
        for line in f:
            x=json.loads(line)["text"]
            if query:
                x=f"Instruct: {instruction}\nQuery:{x}"
            lengths.append(len(t.encode(x,add_special_tokens=True,truncation=False,verbose=False)))
    lengths.sort()
    n=len(lengths)
    return {"count":n,"min":lengths[0],"p25":lengths[(n-1)*25//100],"p50":lengths[(n-1)//2],"p75":lengths[(n-1)*75//100],"p95":lengths[(n-1)*95//100],"max":lengths[-1],"over":{k:sum(x>k for x in lengths) for k in limits}}
result={"instruction":instruction,"queries":stats("queries.jsonl",[512],True),"documents":stats("corpus.jsonl",[4096,8192,16384,32768])}
assert result["queries"]["count"]==10449 and result["documents"]["count"]==355
out=json.dumps(result,indent=2)
(r/"token_length_report.json").write_text(out+"\n")
print(out)
