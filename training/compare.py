"""Compare paired before/after predictions by suite, including order stability."""
import sys,collections
from pathlib import Path
from train import root,read
for name,file in [('bitext',root/'choices/test.jsonl'),('zero',root/'evals/zero.jsonl')]:
    rows=read(file)
    for folder in map(Path,sys.argv[1:]):
        pred=sorted(read(folder/f'{name}-predictions.jsonl'),key=lambda x:x['row'])
        assert len(pred)==len(rows)
        groups=collections.defaultdict(list)
        orders=collections.defaultdict(set)
        for i,(r,p) in enumerate(zip(rows,pred)):
            o=r['options']; q=p['probabilities']
            assert p['row']==i and len(q)==len(o) and abs(sum(q)-1)<1e-5
            assert o[r['answer_index']]==p['expected'] and o[q.index(max(q))]==p['prediction']
            assert p['correct']==(p['expected']==p['prediction'])
            groups[r.get('suite','Bitext')].append(p)
            if r.get('suite')=='E05':orders[r['group']].add(p['prediction'])
        for key,g in groups.items():
            bins=[0.]*10
            for x in g:
                c=max(x['probabilities']);bins[min(9,int(c*10))]+=c-x['correct']
            print(folder,key,'accuracy',round(sum(x['correct'] for x in g)/len(g),4),'ECE',round(sum(map(abs,bins))/len(g),4))
        if orders:print('Order consistency',sum(len(v)==1 for v in orders.values())/len(orders))
