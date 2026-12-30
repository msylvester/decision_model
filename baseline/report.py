import json,collections,pathlib,math
root=pathlib.Path(__file__).resolve().parent
data=[json.loads(s) for s in (root.parent/'choices/train.jsonl').read_text().splitlines()]
rows=[json.loads(s) for s in (root/'predictions.jsonl').read_text().splitlines()]
assert len({r['row'] for r in rows})==len(rows)
for r in rows:
    d=data[r['row']]
    p=r['probabilities']
    assert len(p)==len(d['options']) and abs(sum(p)-1)<1e-5
    assert d['options'][d['answer_index']]==r['expected']
    assert d['options'][p.index(max(p))]==r['prediction']
    assert r['correct']==(r['expected']==r['prediction'])
def metrics(rs):
    n=len(rs)
    if not n:return {}
    correct=sum(r['correct'] for r in rs)
    bins=[0.]*10
    tp=collections.Counter();den=collections.Counter()
    for r in rs:
        c=max(r['probabilities'])
        bins[min(9,int(10*c))]+=c-r['correct']
        den[r['expected']]+=1;den[r['prediction']]+=1
        tp[r['expected']]+=r['correct']
    return dict(count=n,correct=correct,accuracy=round(correct/n,5),macro_f1=round(sum(2*tp[k]/v for k,v in den.items())/len(den),5),chance=round(sum(1/len(r['probabilities']) for r in rs)/n,5),top_label_ece=round(sum(map(abs,bins))/n,5))
report={str(k):metrics([r for r in rows if len(r['probabilities'])==k]) for k in (3,9,27)}
report['all']=metrics(rows)
report['complete']=len(rows)==len(data)
report['batch_inference_seconds']=round(sum(r['batch_seconds']/r['batch_size'] for r in rows),2)
report['frequent_errors']=[dict(expected=a,predicted=b,count=n) for (a,b),n in collections.Counter((r['expected'],r['prediction']) for r in rows if not r['correct']).most_common(10)]
print(report['all'],report['batch_inference_seconds'])
(root/'summary.json').write_text(json.dumps(report,indent=2))
