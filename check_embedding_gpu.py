import sys, torch, transformers
from transformers import AutoModel, AutoTokenizer
print(sys.version, torch.__version__, transformers.__version__, torch.version.cuda)
assert torch.cuda.is_available(), 'CUDA unavailable'
print('GPU:', torch.cuda.get_device_name())
p='/scratch/wen.sit/token-depth/models/Qwen3-Embedding-0.6B'
t=AutoTokenizer.from_pretrained(p, local_files_only=True, padding_side='left')
m=AutoModel.from_pretrained(p, local_files_only=True, torch_dtype=torch.float16).to('cuda').eval()
x=t(['How do solar panels produce electricity?', 'Solar panels turn sunlight into electrical energy.', 'A violin has four strings.'], padding=True, return_tensors='pt').to('cuda')
with torch.inference_mode():
    v=torch.nn.functional.normalize(m(**x, use_cache=False).last_hidden_state[:,-1].float(), dim=1)
    norms=v.norm(dim=1)
    print('Shape:', tuple(v.shape), 'Norms:', norms.tolist(), 'Cosine:', (v@v.T).tolist())
    assert v.shape==(3,1024) and torch.isfinite(v).all() and torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
print('GPU_EMBEDDING_CHECK_PASSED')
