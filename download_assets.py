from pathlib import Path
import json
from huggingface_hub import snapshot_download
root=Path('/scratch/wen.sit/token-depth')
manifest={}
for name,repo,kind,rev,patterns in [('model','Qwen/Qwen3-Embedding-0.6B','model','97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',None),('data','dwzhu/LongEmbed','dataset','10039a580487dacecf79db69166e17ace3ede392',['README.md','narrativeqa/*'])]:
    print('START',repo,flush=True)
    dest=root/('models/Qwen3-Embedding-0.6B' if name=='model' else 'data/LongEmbed')
    snapshot_download(repo_id=repo,repo_type=kind,revision=rev,allow_patterns=patterns,local_dir=str(dest),max_workers=1)
    manifest[name]={'repo':repo,'revision':rev,'path':str(dest)}
    print('DOWNLOADED',repo,flush=True)
for p in (root/'data/LongEmbed/narrativeqa').glob('*.jsonl'):
    count=0
    with p.open() as f:
        for line in f:
            row=json.loads(line); count+=1
    print('VALID_JSONL',p.name,count,'rows',flush=True)
(root/'download_manifest.json').write_text(json.dumps(manifest,indent=2))
print('DOWNLOAD_COMPLETE',flush=True)
