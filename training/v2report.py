"""Compare the seven exams from three ordered run directories."""
import json,sys,collections,math
from pathlib import Path
from train import root,read,sha
folders=list(map(Path,sys.argv[1:]))
assert len(folders)==3
results={}
lock=json.loads((root/'evals/freeze.json').read_text())
lock['targeted']=json.loads((root/'targeted/manifest.json').read_text())['test']['sha256']
for name,path in [('bitext','choices/test.jsonl'),('zero','evals/zero.jsonl'),('targeted','targeted/test.jsonl')]:
    assert sha(root/path)==lock[name]
    rows=read(root/path)
    for k,folder in enumerate(folders):
        if name=='targeted' and k<2:
            pred=[r for r in read(root/f'targeted/v{k}.jsonl') if r['split']=='test']
        else:pred=read(folder/(name+'-predictions.jsonl'))
        assert len(pred)==len(rows)
        for i,r in enumerate(sorted(pred,key=lambda r:r['row'])):
            row=rows[i];p=r['probabilities'];opt=row['options'];truth=opt[row['answer_index']]
            assert r['row']==i and len(p)==len(opt) and min(p)>=0 and abs(sum(p)-1)<1e-5
            guess=opt[p.index(max(p))]
            assert guess==r.get('prediction',guess) and truth==r.get('expected',truth)
            key=row.get('suite',name)
            results.setdefault(key,[[],[],[]])[k].append((guess==truth,max(p),row.get('group',row.get('pair',i)),guess))
out={}
for key,runs in results.items():
    item={}
    for k,run in enumerate(runs):
        groups=collections.defaultdict(list);bins=[0.]*10
        for ok,c,g,y in run:
            groups[g].append((ok,y));bins[min(int(c*10),9)]+=c-ok
        n=len(run);hits=sum(x[0] for x in run)
        metrics=dict(n=n,hits=hits,accuracy=hits/n,ECE=sum(map(abs,bins))/n)
        if len(groups)<n:metrics['all_correct']=sum(all(x[0] for x in group) for group in groups.values())/len(groups)
        if key=='E05':metrics['consistent']=sum(len(set(x[1] for x in group))==1 for group in groups.values())/len(groups)
        item['v'+str(k)]=metrics
    item['fixed']=sum(not a[0] and b[0] for a,b in zip(*runs[1:]))
    item['lost']=sum(a[0] and not b[0] for a,b in zip(*runs[1:]))
    out[key]=item
    print(key,[round(x['accuracy']*100,2) for x in list(item.values())[:3]],item['fixed'],item['lost'])
assert len(out)==7
(root/'targeted/v2-results.json').write_text(json.dumps(out,indent=2))
