import json,collections,hashlib,statistics
from pathlib import Path
root=Path(__file__).resolve().parent
lock=json.loads((root/'freeze.json').read_text())
def read(f):return list(map(json.loads,f.read_text().splitlines()))
def metrics(rs):
 n=len(rs);bins=[0.]*10
 for r in rs:
  c=max(r['probabilities']);bins[min(9,int(10*c))]+=c-r['correct']
 total=sum(r['correct'] for r in rs)
 return dict(n=n,correct=total,accuracy=total/n,mean_confidence=statistics.mean(max(x['probabilities']) for x in rs),ece=sum(map(abs,bins))/n)
report={}
for name,source in [('zero',root/'zero.jsonl'),('bitext',root.parent/'choices/test.jsonl')]:
 assert hashlib.sha256(source.read_bytes()).hexdigest()==lock[name]
 d=read(source)
 pred=sorted(read(root/(name+'-predictions.jsonl')),key=lambda x:x['row'])
 assert len(d)==len(pred)
 groups=collections.defaultdict(list)
 for i,(r,x) in enumerate(zip(d,pred)):
  o=r['options'];pr=x['probabilities']
  assert x['row']==i and len(pr)==len(o) and min(pr)>=0 and abs(sum(pr)-1)<1e-5
  assert x['expected']==o[r['answer_index']] and x['prediction']==o[pr.index(max(pr))]
  assert x['correct']==(x['expected']==x['prediction'])
  groups[r.get('suite',str(len(o)))].append(x)
 report[name]={'overall':metrics(pred),'by_group':{k:metrics(v) for k,v in groups.items()},'inference_seconds':sum(x['batch_seconds']/x['batch_size'] for x in pred)}
 if name=='zero':
  for suite,size in [('E04',4),('E05',5)]:
   block=groups[suite];sets=[block[j:j+size] for j in range(0,500,size)]
   for b in sets:
    assert len({d[x['row']]['observation'] for x in b})==1
    if suite=='E05':
     assert len({d[x['row']]['answer_index'] for x in b})==5 and len({x['expected'] for x in b})==1
   summary={'groups':len(sets),'all_correct':sum(all(x['correct'] for x in b) for b in sets)}
   if suite=='E05':
    summary['same_answer']=sum(len({x['prediction'] for x in b})==1 for b in sets)
    summary['mean_range_correct_probability']=statistics.mean(max(a)-min(a) for a in [[x['probabilities'][d[x['row']]['answer_index']] for x in b] for b in sets])
   else:summary['both_product_questions_correct']=sum(all(x['correct'] for x in b[:2]) for b in sets)
   report[name][suite]=summary
  report[name]['new_questions']={q:metrics([x for x in groups['E02'] if d[x['row']]['question']==q]) for q in sorted({d[x['row']]['question'] for x in groups['E02']})}
 else:
  counts=collections.Counter();tp=collections.Counter()
  for x in pred:
   counts.update([x['prediction'],x['expected']]);tp[x['expected']]+=x['correct']
  report[name]['macro_f1']=statistics.mean(2*tp[k]/n for k,n in counts.items())
(root/'summary.json').write_text(json.dumps(report,indent=2))
