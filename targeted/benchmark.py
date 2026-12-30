import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from gpu import *
from collections import defaultdict
folder=root/'targeted'
@torch.inference_mode()
def run():
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    ids=[tok.encode(s,add_special_tokens=False) for s in SYMBOLS]
    assert all(len(t)==1 for t in ids) and len({t[0] for t in ids})==27
    ids=torch.tensor([t[0] for t in ids],device='cuda')
    assert sha(root/'training/prompt.py')==json.loads((root/'evals/freeze.json').read_text())['prompt']
    inputs=[]
    for k in ['train','test']:
        path=folder/(k+'.jsonl')
        assert sha(path)==json.loads((folder/'manifest.json').read_text())[k]['sha256']
        for i,r in enumerate(read(path)):
            tokens=tok.apply_chat_template([dict(role='user',content=prompt(r))],tokenize=True,add_generation_prompt=True)
            inputs.append((k,i,r,tokens))
    inputs.sort(key=lambda x:len(x[-1]))
    model=Gemma3ForConditionalGeneration.from_pretrained(MODEL,revision=REV,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    net=model.model.language_model
    for name,adapter in [('v0',None),('v1',sys.argv[1])]:
        if adapter:net=PeftModel.from_pretrained(net,adapter).eval()
        with (folder/(name+'.jsonl')).open('x') as f:
            for j in range(0,len(inputs),16):
                group=inputs[j:j+16]
                m=len(group[-1][-1])
                x=torch.tensor([s+[0]*(m-len(s)) for _,_,_,s in group],device='cuda')
                mask=(torch.arange(m,device='cuda')[None,:]<torch.tensor([len(s) for _,_,_,s in group],device='cuda')[:,None]).long()
                n=torch.tensor([len(r['options']) for _,_,r,_ in group],device='cuda')
                probs=score(net,model.lm_head,ids,x,mask,n).softmax(-1).tolist()
                for (k,i,r,_),pr in zip(group,probs):
                    assert abs(sum(pr)-1)<1e-5
                    f.write(json.dumps(dict(split=k,row=i,probabilities=pr[:len(r['options'])]))+'\n')
        print(name,'complete')
if __name__=='__main__':run()
