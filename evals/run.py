import json,time,random,pathlib,hashlib
import mlx.core as mx
from mlx_lm import load
from prompt import prompt
root=pathlib.Path(__file__).resolve().parent
import sys
name=sys.argv[1]
source={'zero':root/'zero.jsonl','bitext':root.parent/'choices/test.jsonl'}[name]
lock=json.loads((root/'freeze.json').read_text())
assert hashlib.sha256(source.read_bytes()).hexdigest()==lock[name] and hashlib.sha256((root/'prompt.py').read_bytes()).hexdigest()==lock['prompt']
modelpath=next((pathlib.Path.home()/'.cache/huggingface/hub/models--mlx-community--gemma-3-text-4b-it-4bit/snapshots').glob('*/model.safetensors')).parent
assert modelpath.name=='4f665a4c50ecfe4ecdc34056ab52fe3e3c4abf9e'
model,t=load(str(modelpath))
lm=model.language_model
symbols='ABCDEFGHIJKLMNOPQRSTUVWXYZ@'
ids=[t.encode(a,add_special_tokens=False) for a in symbols]
assert all(len(a)==1 for a in ids) and len(set(a[0] for a in ids))==27
ids=mx.array([a[0] for a in ids])
def encode(r):
    return t.apply_chat_template([dict(role='user',content=prompt(r))],tokenize=True,add_generation_prompt=True,return_dict=False)
rows=[json.loads(line) for line in source.open()]
def score(group):
    n=max(len(x) for _,x in group)
    x=mx.array([a+[0]*(n-len(a)) for _,a in group])
    h=lm.model(x)[mx.arange(len(group)),mx.array([len(a)-1 for _,a in group])]
    z=(lm.model.embed_tokens.as_linear(h) if lm.tie_word_embeddings else lm.lm_head(h))[:,ids].astype(mx.float32)
    mask=mx.arange(27)[None,:]<mx.array([len(rows[i]['options']) for i,_ in group])[:,None]
    return mx.softmax(mx.where(mask,z,-float('inf')),axis=-1).tolist()
out=root/(name+'-predictions.jsonl')
meta=dict(revision=modelpath.name,sha256=hashlib.sha256(source.read_bytes()).hexdigest(),prompt=hashlib.sha256((root/'prompt.py').read_bytes()).hexdigest(),symbols=symbols)
if out.exists():assert json.loads((root/(name+'-model.json')).read_text())==meta
(root/(name+'-model.json')).write_text(json.dumps(meta,indent=2))
done={json.loads(line)['row'] for line in out.open()} if out.exists() else set()
order=[i for i in range(len(rows)) if i not in done]
random.Random(42).shuffle(order)
print('Loaded',meta,encode(rows[0])[:5])
start=time.monotonic()
with out.open('a') as f:
 for offset in range(0,len(order),384):
    chunk=sorted([(i,encode(rows[i])) for i in order[offset:offset+384]],key=lambda x:len(x[1]))
    for j in range(0,len(chunk),8):
        batch=chunk[j:j+8]
        a=time.monotonic()
        probs=score(batch)
        elapsed=time.monotonic()-a
        for (i,_),p in zip(batch,probs):
            r=rows[i]; opts=r['options'];p=p[:len(opts)]
            assert abs(sum(p)-1)<1e-5
            pred=p.index(max(p)); y=r['answer_index']
            f.write(json.dumps(dict(row=i,correct=pred==y,expected=opts[y],prediction=opts[pred],probabilities=p,batch_seconds=elapsed,batch_size=len(batch)))+'\n')
        f.flush()
        if j==0 or j+8>=len(chunk):print(offset+j+len(batch),round(time.monotonic()-start,2),rows[batch[0][0]]['observation'],max(probs[0]))
