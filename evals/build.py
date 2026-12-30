import random, json, re, hashlib, sys
from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq
p=Path(__file__).resolve().parent
rng=random.Random(709)
def norm(t):return ' '.join(re.findall(r'\w+',t.casefold()))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
used=set()
for split in ['train','validation','calibration','test']:
 for line in (p.parent/'choices'/f'{split}.jsonl').open():
  r=json.loads(line);used.add(norm(r['observation']))
rows=[]
def add(s,g,t,q,o,y,shuffle=True):
 o=list(o)
 if shuffle:rng.shuffle(o)
 assert len(set(o))==len(o) and y in o
 rows.append(dict(suite=s,group=g,observation=t,question=q,options=o,answer_index=o.index(y)))
def sample(f,labels,n):
 table=pq.read_table(Path(sys.argv[1])/(f+'.parquet'))
 names=json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']
 a=list(enumerate(table.to_pylist()));rng.shuffle(a)
 for l in labels:
  k=0
  for i,r in a:
   if names[r['label']]!=l or norm(r['text']) in used:continue
   used.add(norm(r['text']));yield f+'-'+str(i),r['text'],l
   k+=1
   if k==n:break
  assert k==n
classes='activate_my_card change_pin pin_blocked card_swallowed lost_or_stolen_card lost_or_stolen_phone contactless_not_working card_about_to_expire cancel_transfer pending_transfer declined_transfer transfer_fee_charged top_up_limits automatic_top_up top_up_failed verify_source_of_funds transaction_charged_twice exchange_rate cash_withdrawal_charge wrong_amount_of_cash_received'.split()
def pretty(l):return l.replace('_',' ').replace('pin','PIN').replace('top up','top-up')
for g,t,l in sample('bank',classes,25):
 add('E01',g,t,'Which banking issue best matches this request?',map(pretty,classes),pretty(l))
products='laptop tablet camera printer headset keyboard monitor charger router speaker'.split()
for i in range(500):
 kind=i%5; j=i//5
 prod=products[j%10]; a=j//10+1;b=(a+3)%10+1
 yes=(j%2+j//10)%2==0
 t,q,o,y=[
 (f'I called about my {prod} '+(f'{a} days ago.' if yes else f'for the first time today. My order is {a} days old.'),'Does the customer mention calling before today?',['Yes','No'],'Yes' if yes else 'No'),
 (f'I ordered {a} {prod} units and received {a if yes else b}.','Did the quantity received match the quantity ordered?',['Yes','No'],'Yes' if yes else 'No'),
 (f'For the {prod} order, email me in {a} hours. '+('Please do not call.' if yes else 'Actually, call me instead of emailing.'),'Which contact method is requested last?',['Phone','Email'],'Email' if yes else 'Phone'),
 (f'My {prod} stopped working after {a} days. '+['There is no rush.','I need this fixed today.','I need help immediately.'][j%3],'Which deadline does the customer state?',['No rush','Today','Immediately'],['No rush','Today','Immediately'][j%3]),
 (f'My {prod} order has been open for {a} days. '+['I am happy with your service.','I am annoyed with the service.','I am furious about this.'][j%3],'How frustrated does the customer sound?',['Calm','Irritated','Furious'],['Calm','Irritated','Furious'][j%3])][kind]
 add('E02',f'q{i}',t,q,o,y)
topics=['World','Sports','Business','Sci/Tech']
for g,t,l in sample('news',topics,125):
 add('E03',g,t,'Which section best fits this news item?',topics,l)
for i in range(125):
 a,b,c=rng.sample(products,3);n=i//10+1;m=n if i%2 else n+1
 t=f'I bought {n} units of the {a} and received {m} units of the {b}. '+['Delivery was promised for Tuesday and arrived Monday.','Delivery was promised for Tuesday and arrived Tuesday.','It arrived on Monday.'][i%3]
 opts=[a,b,c];rng.shuffle(opts)
 for q,o,y in [('Which product was ordered?',opts,a),('Which product arrived?',opts,b),('Was the quantity correct?',['Yes','No'],'Yes' if n==m else 'No'),('Was it delivered early?',['Yes','No','Unknown'],['Yes','No','Unknown'][i%3])]:
  add('E04',f'pair{i}',t,q,o,y,o is not opts)
for g,t,l in sample('bank',classes,5):
 o=[pretty(l)]+rng.sample([pretty(x) for x in classes if x!=l],4);rng.shuffle(o)
 for k in range(5):add('E05',g,t,'Which banking issue best matches this request?',o[k:]+o[:k],pretty(l),False)
assert Counter(r['suite'] for r in rows)=={f'E0{i}':500 for i in range(1,6)}
groups={}
for r in rows:
 if r['suite'] in ('E02','E04'):assert norm(r['observation']) not in used
 assert groups.setdefault(norm(r['observation']),r['group'])==r['group']
assert len(groups)==1725
dest=p/'zero.jsonl'
content=''.join(json.dumps(r)+'\n' for r in rows)
if dest.exists():assert dest.read_text()==content
else:dest.write_text(content)
manifest={s:sha(f) for s,f in [('zero',dest),('bitext',p.parent/'choices/test.jsonl'),('prompt',p/'prompt.py')]}
lock=p/'freeze.json'
if lock.exists():assert json.loads(lock.read_text())==manifest
else:lock.write_text(json.dumps(manifest,indent=2))
print(manifest)
