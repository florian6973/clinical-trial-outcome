import sys,json,time,os
from pathlib import Path
import mlx.core as mx
from mlx_lm import load,batch_generate
from mlx_lm.models.cache import make_prompt_cache
size=sys.argv[1]
variant=sys.argv[2]
modeldir=next((Path.home()/('.cache/huggingface/hub/models--mlx-community--'+size+'/snapshots')).iterdir())
output=Path(f'{size}_{variant}.jsonl')
mx.set_cache_limit(512*1024*1024)
mx.random.seed(20261222)
begin=time.time()
model,tok=load(str(modeldir),adapter_path='adapter'+size if variant=='lora' else None)
model.eval()
def encode(history,gen=True):return tok.apply_chat_template(history,tokenize=True,add_generation_prompt=gen,return_dict=False)
inputs=json.load(open(variant+'.json'))
ids={k:encode(v) for k,v in inputs.items()}
pfx=os.path.commonprefix(list(ids.values()))
cache=make_prompt_cache(model)
for j in range(0,len(pfx),128):
 model(mx.array([pfx[j:j+128]]),cache=cache);mx.eval([c.state for c in cache])
mx.eval([c.state for c in cache])
done={json.loads(l)['case'] for l in output.read_text().splitlines()} if output.exists() else set()
todo=sorted(set(ids)-done,key=lambda k:(len(ids[k]),k))
print('cached prefix',len(pfx),'max prompt',max(map(len,ids.values())),flush=True)
bs=4 if '32B' in size else 12
for i in range(0,len(todo),bs):
 ks=todo[i:i+bs]
 batch=[ids[k][len(pfx):] for k in ks]
 result=batch_generate(model,tok,batch,prompt_caches=[cache for k in ks],max_tokens=64,prefill_batch_size=min(3,bs),completion_batch_size=bs,prefill_step_size=256)
 assert len(result.texts)==len(ks)
 with output.open('a') as f:
  for k,y in zip(ks,result.texts):print(json.dumps({'case':k,'raw':y,'tokens_in':len(ids[k])},ensure_ascii=False),file=f)
 print(size,variant,len(done)+i+len(ks),len(ids),round(time.time()-begin),'seconds','peak GB',round(mx.get_peak_memory()/1e9,2),flush=True)
