from pathlib import Path
from collections import defaultdict,Counter
import json,hashlib
p=Path(__file__).resolve().parent
def read(f):return list(map(json.loads,(p/(f+'.jsonl')).read_text().splitlines()))
data={}
for k,v in json.loads((p/'manifest.json').read_text()).items():
 assert hashlib.sha256((p/(k+'.jsonl')).read_bytes()).hexdigest()==v['sha256']
 groups=defaultdict(list)
 for i,r in enumerate(read(k)):
  data[k,i]=r;groups[r['pair']].append(r)
  assert len(set(r['options']))==len(r['options']) and 0<=r['answer_index']<len(r['options'])
 for a,b in groups.values():
  assert a['options']==b['options'] and a['question']==b['question'] and a['answer_index']!=b['answer_index']
 print(k,len(groups),'pairs')
summary={}
for model in ['v0','v1','v2']:
 if not (p/(model+'.jsonl')).exists():continue
 rows=read(model)
 assert len(rows)==len(data) and {(r['split'],r['row']) for r in rows}==set(data)
 result={}
 for split in ['train','test']:
  pairs=defaultdict(list);cats=defaultdict(list);bins=[0.]*10
  for row in rows:
   if row['split']!=split:continue
   d=data[split,row['row']];q=row['probabilities']
   assert len(q)==len(d['options']) and min(q)>=0 and abs(sum(q)-1)<1e-5
   c=max(q);ok=q.index(c)==d['answer_index']
   pairs[d['pair']].append(ok);cats[d['pair'].split('-')[1]].append(ok)
   bins[min(9,int(10*c))]+=c-ok
  n=2*len(pairs)
  result[split]=dict(accuracy=sum(map(sum,pairs.values()))/n,both_correct=sum(map(all,pairs.values()))/len(pairs),ece=sum(map(abs,bins))/n,per_topic={k:sum(v)/len(v) for k,v in cats.items()})
 summary[model]=result
if summary:
 print(summary);(p/'summary.json').write_text(json.dumps(summary,indent=2))
