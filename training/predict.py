"""Run with the decision_model repo's training folder on PYTHONPATH."""
import json,sys
from pathlib import Path
from gpu import torch,MODEL,REV,AutoTokenizer,Gemma3ForConditionalGeneration,PeftModel,prompt,SYMBOLS,score
@torch.inference_mode()
def main():
    t=AutoTokenizer.from_pretrained(MODEL,revision=REV)
    m=Gemma3ForConditionalGeneration.from_pretrained(MODEL,revision=REV,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
    net=PeftModel.from_pretrained(m.model.language_model,Path(sys.argv[1])).eval()
    codes=[t.encode(s,add_special_tokens=False) for s in SYMBOLS]
    assert all(len(x)==1 for x in codes)
    ids=torch.tensor([x[0] for x in codes],device='cuda')
    for line in sys.stdin:
        r=json.loads(line);o=r['options'];n=len(o)
        assert 2<=n<=27 and len(set(o))==n
        seq=t.apply_chat_template([dict(role='user',content=prompt(r))],tokenize=True,add_generation_prompt=True)
        x=torch.tensor([seq],device='cuda')
        logits=score(net,m.lm_head,ids,x,torch.ones_like(x),torch.tensor([n],device='cuda'))
        print(json.dumps(dict(zip(o,logits[0,:n].softmax(-1).tolist()))),flush=True)
if __name__=='__main__':main()
