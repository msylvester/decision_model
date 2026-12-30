from pathlib import Path
import json,sys,hashlib,collections
import numpy as np
p=Path(__file__).resolve().parent
src=Path(sys.argv[1])
def read(path):return list(map(json.loads,path.read_text().splitlines()))
assert hashlib.sha256((src/'exam.jsonl').read_bytes()).hexdigest()==json.loads((p/'freeze.json').read_text())['exam']
exam=read(src/'exam.jsonl')
assert len(exam)==3000
pred=[]
for v in ['v0','v1','v2']:
 rows=sorted(read(p/(v+'.jsonl')),key=lambda x:x['row'])
 assert len(rows)==len(exam)
 for i,(r,d) in enumerate(zip(rows,exam)):
  assert r['row']==i and len(r['p'])==len(d['options']) and min(r['p'])>=0 and abs(sum(r['p'])-1)<1e-5
 pred.append(rows)
def stats(obs):
 acc=obs[:,:,0].mean(axis=0)
 ece=[]
 for v in range(3):
  correct,prob=obs[:,v,:].T
  idx=np.minimum((prob*10).astype(int),9)
  ece.append(abs(np.bincount(idx,weights=prob-correct)).sum()/len(prob))
 return dict(accuracy=acc.tolist(),ece=ece,delta=float(acc[2]-acc[0]))
idx=collections.defaultdict(list)
for i,d in enumerate(exam):idx[d['task']].append(i)
assert len(idx)==6 and all(len(ix)==500 for ix in idx.values())
obs=np.array([[[np.argmax(v[i]['p'])==d['answer_index'],max(v[i]['p'])] for v in pred] for i,d in enumerate(exam)])
rng=np.random.default_rng(229)
results={};samples=[]
for k,ix in idx.items():
 a=obs[ix];group=2 if k=='new_rules' else 1
 delta=(a[:,2,0]-a[:,0,0]).reshape(-1,group).mean(1)
 sim=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(1)
 samples.append(sim)
 results[k]=dict(**stats(a),ci95=np.quantile(sim,[.025,.975]).tolist())
 if group==2:
  assert all(exam[i]['id']==exam[i+1]['id'] for i in ix[::2])
  results[k]['both']=a[:,:,0].reshape(-1,2,3).min(1).mean(0).tolist()
results['overall']=dict(**stats(obs),ci95=np.quantile(np.mean(samples,axis=0),[.025,.975]).tolist())
results['overall']['pass']=bool(results['overall']['ci95'][0]>0 and results['overall']['accuracy'][2]>=.8)
results['public_only']=stats(obs[:2500])
(p/'summary.json').write_text(json.dumps(results,indent=2))
for k,r in results.items():print(k,r)
