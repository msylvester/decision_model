"""Local Gemma 3 decision scoring. Default mode is a disposable smoke test."""
import argparse,collections,hashlib,json,math,random,tempfile,time
from pathlib import Path
from prompt import prompt
here=Path(__file__).resolve().parent
root=here.parent
cfg=json.loads((here/'config.json').read_text())
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def split():
    rng=random.Random(cfg['seed'])
    checks=json.loads((root/'mixed/audit.json').read_text())['checksums']
    def checked(k):
        f=root/'mixed'/(k+'.jsonl')
        assert sha(f)==checks[f.name]
        return read(f)
    dev={}; excluded=set()
    for k in ['alternative','banking','news','order','comprehension']:
        groups=collections.defaultdict(list)
        for x in checked(k):groups[x['group']].append(x)
        selected=rng.sample(sorted(groups),100//len(next(iter(groups.values()))))
        dev[k]=[x for g in selected for x in groups[g]]
        excluded.update(x['observation'] for x in dev[k])
    dev['bitext']=rng.sample(read(root/'choices/validation.jsonl'),100)
    train=[x for x in checked('train') if x['observation'] not in excluded]
    assert len(train)==21399 and all(len(d)==100 for d in dev.values())
    assert not set(x['observation'] for x in train).intersection(x['observation'] for d in dev.values() for x in d)
    for x in train+sum(dev.values(),[]):
        n=len(x['options'])
        assert 2<=n<=27 and len(set(x['options']))==n and 0<=x['answer_index']<n
        assert prompt(x)==prompt({k:x[k] for k in ['question','observation','options']})
    return train,dev

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke','train','check'],default='smoke',nargs='?')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    train,dev=split()
    print('Train',len(train),'validation',sum(map(len,dev.values())))
    assert sha(here/'prompt.py')==json.loads((root/'evals/freeze.json').read_text())['prompt']
    if args.mode=='check':return
    import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.lora import LoRALinear
    mx.random.seed(cfg['seed'])
    model,t=load(str(Path.home()/'.cache/huggingface/hub/models--mlx-community--gemma-3-text-4b-it-4bit/snapshots'/cfg['revision']))
    lm=model.language_model
    symbols='ABCDEFGHIJKLMNOPQRSTUVWXYZ@'
    ids=[t.encode(a,add_special_tokens=False) for a in symbols]
    assert all(len(a)==1 for a in ids) and len({a[0] for a in ids})==27
    ids=mx.array([a[0] for a in ids])
    def encode(r):
        return t.apply_chat_template([dict(role='user',content=prompt(r))],tokenize=True,add_generation_prompt=True,return_dict=False)
    def batch(rs):
        seq=[encode(x) for x in rs]; n=max(map(len,seq))
        assert n<=lm.args.max_position_embeddings
        return (mx.array([s+[0]*(n-len(s)) for s in seq]),mx.array([len(s)-1 for s in seq]),mx.array([len(x['options']) for x in rs]),mx.array([x['answer_index'] for x in rs]))
    def logits(m,x,last,num):
        h=m.model(x)[mx.arange(len(x)),last]
        z=(m.model.embed_tokens.as_linear(h) if m.tie_word_embeddings else m.lm_head(h))[:,ids].astype(mx.float32)
        return mx.where(mx.arange(27)[None,:]<num[:,None],z,-1e9)
    def loss(m,x,last,num,y):
        return nn.losses.cross_entropy(logits(m,x,last,num),y,reduction='mean')
    smoke=args.mode=='smoke'
    if smoke:
        examples=[next(x for x in train if len(x['options'])==n) for n in (2,3,4,5,9,20,27)]
        probe=batch(examples)
        base=logits(lm,*probe[:3]);mx.eval(base)
    lm.freeze()
    for layer in lm.layers[-cfg['layers']:]:
        for proj in ['q_proj','v_proj']:
            setattr(layer.self_attn,proj,LoRALinear.from_base(getattr(layer.self_attn,proj),r=cfg['rank'],scale=cfg['scale']))
    def params():return dict(tree_flatten(lm.trainable_parameters()))
    assert len(params())==4*cfg['layers'] and all(k.endswith(('lora_a','lora_b')) for k in params())
    count=sum(x.size for x in params().values())
    print('Adapter parameters',count)
    opt=optim.AdamW(learning_rate=cfg['lr'])
    grad=nn.value_and_grad(lm,loss)
    def step(b):
        value,g=grad(lm,*b)
        opt.update(lm,g)
        mx.eval(value,lm.trainable_parameters(),opt.state)
        assert math.isfinite(value.item())
        return value.item()
    if smoke:
        assert mx.allclose(base,logits(lm,*probe[:3])).item()
        probs=mx.softmax(base,axis=-1).tolist()
        for r,p in zip(examples,probs):
            assert abs(sum(p)-1)<1e-5 and not any(p[len(r['options']):])
        before=step(probe)
        for _ in range(3):step(probe)
        after=loss(lm,*probe).item()
        assert math.isfinite(after) and before!=after
        with tempfile.TemporaryDirectory() as d:
            path=str(Path(d)/'smoke.safetensors')
            mx.save_safetensors(path,params())
            saved=mx.load(path)
            assert all(mx.array_equal(v,saved[k]).item() for k,v in params().items())
            lm.load_weights(path,strict=False)
            assert abs(loss(lm,*probe).item()-after)<1e-4
        print('PASS',before,after,'peak GB',mx.get_peak_memory()/1e9)
        return
    if not args.out:parser.error('train requires --out NEW_DIRECTORY')
    dest=args.out;dest.mkdir(parents=True,exist_ok=False)
    (dest/'config.json').write_text(json.dumps(cfg))
    rng=random.Random(cfg['seed'])
    b=cfg['batch']
    def batches(rs):
        for i in range(0,len(rs),b):yield batch(rs[i:i+b])
    def validate():
        lm.eval()
        scores={}
        for name,rs in dev.items():
            scores[name]=sum(mx.sum(mx.argmax(logits(lm,x,last,num),axis=-1)==y).item() for x,last,num,y in batches(rs))/len(rs)
        lm.train()
        print(scores,flush=True)
        return scores
    best=-1
    for epoch in range(cfg['epochs']+1):
        if epoch:
            rng.shuffle(train)
            for i,bt in enumerate(batches(train),1):
                cost=step(bt)
                if i%100==0:print(epoch,i,cost,flush=True)
                if i%500==0:mx.save_safetensors(str(dest/'latest.safetensors'),params())
        scores=validate()
        score=sum(scores.values())/len(scores)
        with (dest/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(epoch=epoch,mean=score,tasks=scores))+'\n')
        mx.save_safetensors(str(dest/f'epoch-{epoch}.safetensors'),params())
        if score>best:
            best=score
            mx.save_safetensors(str(dest/'best.safetensors'),params())
if __name__=='__main__':main()
