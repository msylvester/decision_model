import sys,hashlib,json,time
from pathlib import Path
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p.parent/'training'))
from gpu import MODEL,REV,SYMBOLS,torch,AutoTokenizer,Gemma3ForConditionalGeneration,PeftModel,score,sha,read
from neutral import prompt
@torch.inference_mode()
def run():
 folder=Path(sys.argv[1])
 lock=json.loads((p/'freeze.json').read_text())
 assert sha(folder/'exam.jsonl')==lock['exam'] and sha(p/'neutral.py')==lock['prompt']
 t=AutoTokenizer.from_pretrained(MODEL,revision=REV)
 tokens=[t.encode(s,add_special_tokens=False) for s in SYMBOLS]
 assert all(len(x)==1 for x in tokens) and len(set(x[0] for x in tokens))==27
 ids=torch.tensor([x[0] for x in tokens],device='cuda')
 data=read(folder/'exam.jsonl')
 sequences=[t.apply_chat_template([dict(role='user',content=prompt(r))],tokenize=True,add_generation_prompt=True) for r in data]
 order=sorted(range(len(data)),key=lambda i:len(sequences[i]))
 for version in ['v0','v1','v2']:
  # Fresh backbone for every version, with no stacked adapters.
  model=Gemma3ForConditionalGeneration.from_pretrained(MODEL,revision=REV,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
  net=model.model.language_model
  if version!='v0':net=PeftModel.from_pretrained(net,folder/version).eval()
  start=time.monotonic()
  with (folder/(version+'.jsonl')).open('x') as f:
   j=0
   while j<len(order):
    b=order[j:j+16]
    while len(b)>1 and len(sequences[b[-1]])*len(b)>6500:b.pop()
    j+=len(b);m=len(sequences[b[-1]])
    assert m<=model.config.text_config.max_position_embeddings
    x=torch.tensor([sequences[i]+[0]*(m-len(sequences[i])) for i in b],device='cuda')
    mask=(torch.arange(m,device='cuda')[None,:]<torch.tensor([len(sequences[i]) for i in b],device='cuda')[:,None]).long()
    n=torch.tensor([len(data[i]['options']) for i in b],device='cuda')
    probs=score(net,model.lm_head,ids,x,mask,n).softmax(-1).tolist()
    for i,q in zip(b,probs):
     assert abs(sum(q)-1)<1e-5
     f.write(json.dumps(dict(row=i,p=q[:len(data[i]['options'])]))+'\n')
  print(version,'complete',round(time.monotonic()-start,1),flush=True)
  del net,model
  torch.cuda.empty_cache()
if __name__=='__main__':run()
