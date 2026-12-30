"""Single-GPU option scoring and Q/V LoRA. Tiny mode uses CPU, no downloads."""
import argparse, json, random, time, tempfile
from pathlib import Path
import torch
from torch import nn
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration
from peft import LoraConfig, get_peft_model, PeftModel
from train import root, cfg, split, sha, read, prompt
MODEL='unsloth/gemma-3-4b-it'
REV='bf46152c47f5dd20b896357cb51abc4c03b8ee8c'
SYMBOLS='ABCDEFGHIJKLMNOPQRSTUVWXYZ@'

def adapt(net):
    conf=LoraConfig(r=cfg['rank'],lora_alpha=int(cfg['rank']*cfg['scale']),
        target_modules=[f'layers.{i}.self_attn.{proj}' for i in range(len(net.layers)-cfg['layers'],len(net.layers)) for proj in ('q_proj','v_proj')])
    m=get_peft_model(net,conf)
    names=[n for n,p in m.named_parameters() if p.requires_grad]
    assert len(names)==cfg['layers']*4 and all('lora_' in n for n in names)
    return m

def score(net,head,ids,x,mask,n):
    h=net(input_ids=x,attention_mask=mask,use_cache=False).last_hidden_state
    h=h[torch.arange(len(x),device=x.device),mask.sum(1)-1]
    z=head(h).index_select(1,ids).float()
    return z.masked_fill(torch.arange(len(ids),device=x.device)[None,:]>=n[:,None],-torch.inf)

def update(net,opt,z,y):
    loss=nn.functional.cross_entropy(z,y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
    opt.step()
    return loss.item()

def tiny():
    from transformers import Gemma3TextConfig,Gemma3TextModel
    c=Gemma3TextConfig(vocab_size=100,hidden_size=32,intermediate_size=64,num_hidden_layers=8,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8)
    def base():return Gemma3TextModel(c).requires_grad_(False)
    b=base(); weights={k:v.clone() for k,v in b.state_dict().items()}
    head=nn.Linear(32,100,bias=False).requires_grad_(False)
    x=torch.randint(1,99,(7,15)); mask=(torch.arange(15)[None,:]<torch.arange(9,16)[:,None]).long()
    n=torch.tensor([2,3,4,5,9,20,27]); args=(head,torch.arange(27),x,mask,n)
    orig=score(b,*args); net=adapt(b); z=score(net,*args)
    assert torch.allclose(z,orig) and all(not p[k:].any() for p,k in zip(z.softmax(-1),n))
    value=update(net,torch.optim.AdamW(net.parameters(),lr=.001),z,n-1)
    updated=score(net,*args)
    assert not torch.allclose(orig,updated)
    with tempfile.TemporaryDirectory() as d:
        net.save_pretrained(d)
        restored=base();restored.load_state_dict(weights)
        assert torch.allclose(updated,score(PeftModel.from_pretrained(restored,d),*args),atol=1e-5)
    print('PASS CPU tiny Gemma: mask, gradient, update, reload',value)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['tiny','pilot','train','eval'])
    a.add_argument('--out',type=Path)
    a.add_argument('--adapter',type=Path)
    a.add_argument('--batch',type=int,default=8)
    a.add_argument('--steps',type=int,default=40)
    a.add_argument('--v2',action='store_true')
    a.add_argument('--epochs',type=int)
    args=a.parse_args()
    if args.epochs is not None:
        if args.mode!='train' or args.epochs<1:a.error('positive --epochs for training only')
        cfg['epochs']=args.epochs
    torch.manual_seed(cfg['seed'])
    if args.mode=='tiny':return tiny()
    if not args.out or args.batch<1 or args.steps<1:a.error('Supply a new --out path and positive batch/steps')
    if args.adapter and args.mode!='eval':a.error('--adapter is for eval only')
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(), 'Expose one BF16 CUDA GPU'
    if args.v2:
        from v2 import expanded
        train,dev=expanded()
    else:train,dev=split()
    lock=json.loads((root/'evals/freeze.json').read_text())
    assert sha(root/'training/prompt.py')==lock['prompt']
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    ids=[tok.encode(s,add_special_tokens=False) for s in SYMBOLS]
    assert all(len(i)==1 for i in ids) and len(set(i[0] for i in ids))==27
    ids=torch.tensor([i[0] for i in ids],device='cuda')
    model=Gemma3ForConditionalGeneration.from_pretrained(MODEL,revision=REV,dtype=torch.bfloat16,
        attn_implementation='sdpa').requires_grad_(False).to('cuda')
    net=model.model.language_model
    head=model.lm_head
    if args.adapter:net=PeftModel.from_pretrained(net,args.adapter)
    elif args.mode!='eval':net=adapt(net)
    def encode(r):
        return tok.apply_chat_template([dict(role='user',content=prompt(r))],tokenize=True,add_generation_prompt=True)
    def batches(rows):
        for i in range(0,len(rows),args.batch):
            group=rows[i:i+args.batch]
            seq=[encode(r) for r in group];m=max(map(len,seq))
            assert m<=model.config.text_config.max_position_embeddings
            x=torch.tensor([s+[0]*(m-len(s)) for s in seq],device='cuda')
            mask=(torch.arange(m,device='cuda')[None,:]<torch.tensor(list(map(len,seq)),device='cuda')[:,None]).long()
            n=torch.tensor([len(r['options']) for r in group],device='cuda')
            y=torch.tensor([r['answer_index'] for r in group],device='cuda')
            yield score(net,head,ids,x,mask,n),y
    @torch.no_grad()
    def evaluate(rows,path=None):
        net.eval()
        ps=torch.cat([z.softmax(-1) for z,y in batches(rows)]).cpu()
        assert torch.isfinite(ps).all()
        if path:
            with path.open('w') as f:
                for i,(r,p) in enumerate(zip(rows,ps)):
                    o=r['options'];pred=int(p.argmax());y=r['answer_index']
                    f.write(json.dumps(dict(row=i,correct=y==pred,expected=o[y],prediction=o[pred],probabilities=p[:len(o)].tolist()))+'\n')
        return (ps.argmax(1)==torch.tensor([r['answer_index'] for r in rows])).float().mean().item()
    def record(**d):
        print(d,flush=True)
        with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
    record(training_rows=len(train),model=MODEL,revision=REV,config=cfg,batch=args.batch,mode=args.mode,adapter=str(args.adapter),gpu=torch.cuda.get_device_name())
    if args.mode=='eval':
        for k,path in [('zero',root/'evals/zero.jsonl'),('bitext',root/'choices/test.jsonl')]:
            assert sha(path)==lock[k]
            record(dataset=k,accuracy=evaluate(read(path),out/(k+'-predictions.jsonl')))
        if args.v2:
            record(dataset='targeted',accuracy=evaluate(read(root/'targeted/test.jsonl'),out/'targeted-predictions.jsonl'))
        return
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=cfg['lr'])
    rng=random.Random(cfg['seed']);pilot=args.mode=='pilot'
    def validate(epoch):
        scores={k:evaluate(v[:8] if pilot else v) for k,v in dev.items()}
        avg=sum(scores.values())/len(scores)
        record(epoch=epoch,validation=scores,mean=avg)
        return avg
    best=validate(0)
    net.save_pretrained(out/'best')
    for epoch in range(1,cfg['epochs']+1):
        rng.shuffle(train);net.train()
        subset=train[:args.steps*args.batch] if pilot else train
        start=time.monotonic()
        for i,(z,y) in enumerate(batches(subset),1):
            cost=update(net,opt,z,y)
            if i%20==0:record(step=i,loss=cost)
            if i%500==0:net.save_pretrained(out/'latest')
        elapsed=time.monotonic()-start
        record(seconds=elapsed,estimated_epoch_minutes=elapsed*len(train)/len(subset)/60,peak_GB=torch.cuda.max_memory_allocated()/1e9)
        net.save_pretrained(out/f'epoch-{epoch}')
        value=validate(epoch)
        if value>best:
            net.save_pretrained(out/'best');best=value
if __name__=='__main__':main()
