import json, random, sys, re, hashlib, collections
from pathlib import Path
import pyarrow.parquet as pq
root=Path(__file__).resolve().parent
src=Path(sys.argv[1])
rng=random.Random(121)
def read(p):return list(map(json.loads,p.read_text().splitlines()))
def key(s):return ' '.join(re.findall(r'\w+',s.casefold()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,rows):
 p=root/name
 p.write_text(''.join(json.dumps(r)+'\n' for r in rows))
 assert read(p)==rows
lock=json.loads((root.parent/'evals/freeze.json').read_text())
for k,f in [('zero','evals/zero.jsonl'),('bitext','choices/test.jsonl'),('prompt','evals/prompt.py')]:assert sha(root.parent/f)==lock[k]
base=read(root.parent/'choices/train.jsonl')
held=[r for f in ['choices/test.jsonl','choices/validation.jsonl','choices/calibration.jsonl','evals/zero.jsonl'] for r in read(root.parent/f)]
blocked={key(r['observation']) for r in held}
used=blocked|{key(r['observation']) for r in base}
def claim(t):
 assert key(t) not in used
 used.add(key(t))
data=[]
def add(task,g,t,q,o,y,shuffle=True):
 o=list(o)
 if shuffle:rng.shuffle(o)
 assert len(o)==len(set(o)) and y in o
 data.append(dict(task=task,group=g,observation=t,question=q,options=o,answer_index=o.index(y)))
classes='activate_my_card change_pin pin_blocked card_swallowed lost_or_stolen_card lost_or_stolen_phone contactless_not_working card_about_to_expire cancel_transfer pending_transfer declined_transfer transfer_fee_charged top_up_limits automatic_top_up top_up_failed verify_source_of_funds transaction_charged_twice exchange_rate cash_withdrawal_charge wrong_amount_of_cash_received'.split()
def pretty(l):return l.replace('_',' ').replace('pin','PIN').replace('top up','top-up')
topics=['World','Sports','Business','Sci/Tech']
bankq=['Which banking issue best matches this request?','Which banking problem is described here?','Choose the closest banking intent.']
for f,labels in [('bank',classes),('news',topics)]:
 table=pq.read_table(src/(f+'-train.parquet'))
 names=json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']
 pools={l:[] for l in labels}
 for i,r in enumerate(table.to_pylist()):
  l=names[r['label']]
  if l in pools:pools[l].append((i,r['text']))
 for pool in pools.values():rng.shuffle(pool)
 for j in range(1200 if f=='bank' else 1000):
  for l in sorted(labels,key=lambda l:(labels.index(l)-j)%len(labels)):
   while pools[l] and key(pools[l][-1][1]) in used:pools[l].pop()
   if pools[l]:break
  i,t=pools[l].pop();claim(t);g=f+'-train-'+str(i)
  if f=='news':
   add('news',g,t,rng.choice(['Which section best fits this news item?','Select the most relevant news desk.','What is the main topic of this story?']),topics,l)
  elif j<200:
   o=[pretty(l)]+list(map(pretty,rng.sample([a for a in classes if a!=l],4)))
   rng.shuffle(o);q=rng.choice(bankq)
   for k in range(5):add('order',g,t,q,o[k:]+o[:k],pretty(l),False)
  else:add('banking',g,t,rng.choice(bankq),map(pretty,classes),pretty(l))
products='kettle blender toaster lamp fan vacuum iron heater radio clock drill scale mixer kettle oven scanner fridge camera speaker tablet'.split()
products=list(dict.fromkeys(products))
tickets=rng.sample(range(10000,90000),1000)
for j in range(200):
 p=rng.choice(products);n=rng.randrange(2,18);m=n if j%2 else n+rng.choice([-1,1,2])
 a=j%2;b=j%3
 ticket=tickets.pop()
 cases=[
 (['Today is my first call about the','Yesterday I phoned your team about the'][a]+f' {p}. Ticket {ticket}.',['Did the caller contact us by phone on an earlier day?','Was there a phone call before today?'],['No','Yes'],a),
 (f'Order {ticket} lists {n} units of the {p}. I counted {m} in the box.',['Do the two counts agree?','Did the buyer receive the requested number of items?'],['No','Yes'],a),
 (f'About ticket {ticket}, '+['I said to email me earlier. Please ring me instead.','I originally asked for a call. Write to me by email instead.'][a],['What is the final contact preference?','How should support respond now?'],['Phone','Email'],a),
 (f'Ticket {ticket} concerns my {p}. '+['Whenever you have time is fine.','Please sort it out before the end of today.','Please fix this right now.'][b],['When is a resolution needed?','What timing has the customer requested?'],['No rush','Today','Immediately'],b),
 (f'Regarding case {ticket}, '+['I am quite content with how this went.','This is getting on my nerves a bit.','I am absolutely outraged by the treatment I received.'][b],['Which frustration level fits the message?','How irritated is this person?'],['Calm','Irritated','Furious'],b)]
 for k,(t,qs,o,y) in enumerate(cases):
  t=t.replace(str(ticket),str(tickets.pop())) if k else t
  claim(t);add('alternative',f'alt-{j}-{k}',t,rng.choice(qs),o,o[y])
j=0
while j<250:
 a,b,c=rng.sample(products,3);n=rng.randrange(2,20);m=n if j%2 else n+1
 x=f'The purchase was for {n} units of the {a}.';z=f'The shipment contained {m} units of the {b}.'
 t=' '.join(rng.sample([x,z],2))+' '+['The parcel came Wednesday, one day before the promised Thursday.','It arrived on Friday as promised.','It arrived Friday. No delivery estimate was given.'][j%3]
 if key(t) in used:continue
 claim(t);o=[a,b,c];rng.shuffle(o)
 for q,options,y in [('What did the buyer purchase?',o,a),('What was in the shipment?',o,b),('Did the shipment contain the requested number of units?',['Yes','No'],'Yes' if n==m else 'No'),('Did the parcel arrive ahead of schedule?',['Yes','No','Unknown'],['Yes','No','Unknown'][j%3])]:
  add('comprehension','pair-'+str(j),t,q,options,y,options is not o)
 j+=1
for task in ['banking','alternative','news','comprehension','order']:
 subset=[r for r in data if r['task']==task]
 assert len(subset)==1000
 save(task+'.jsonl',subset)
groups=collections.defaultdict(list)
for r in data:groups[r['group']].append(r)
assert len(groups)==3450
for group in groups.values():
 assert len({r['observation'] for r in group})==1
 if group[0]['task']=='order':
  assert {r['answer_index'] for r in group}==set(range(5)) and len({r['options'][r['answer_index']] for r in group})==1
 if group[0]['task']=='comprehension':assert len({r['question'] for r in group})==4
mixed=base+[{k:r[k] for k in base[0]} for r in data]
rng.shuffle(mixed)
assert len(mixed)==21899 and not blocked.intersection(key(r['observation']) for r in mixed)
assert len(set(json.dumps(r,sort_keys=True) for r in mixed))==len(mixed)
save('train.jsonl',mixed)
report=dict(total=len(mixed),added=len(data),new_observations=len(groups),normalized_overlap=0,checksums={f.name:sha(f) for f in [*root.glob('*.jsonl'),*src.glob('*-train.parquet')]},frozen=lock)
(root/'audit.json').write_text(json.dumps(report,indent=2))
print(report['total'])
