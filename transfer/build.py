import sys,random,re,json,hashlib,subprocess
from pathlib import Path
import pyarrow.parquet as pq
here=Path(__file__).resolve().parent
src=Path(sys.argv[1]);src.mkdir(exist_ok=True,parents=True)
sources={
'boolq':'google/boolq/resolve/35b264d03638db9f4ce671b711558bf7ff0f80d5/data/validation-00000-of-00001.parquet',
'ai2_arc':'allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet',
'snli':'stanfordnlp/snli/resolve/cdb5c3d5eed6ead6e5a341c8e56e669bb666725b/plain_text/test-00000-of-00001.parquet',
'sst5':'SetFit/sst5/resolve/e51bdcd8cd3a30da231967c1a249ba59361279a3/test.jsonl',
'commonsense_qa':'tau/commonsense_qa/resolve/94630fe30dad47192a8546eb75f094926d47e155/data/validation-00000-of-00001.parquet'}
rng=random.Random(7319)
def norm(s):return ' '.join(re.findall(r'\w+',s.casefold()))
used=set()
for split in ['mixed/train','targeted/train','targeted/test','evals/zero','choices/test','choices/validation','choices/calibration']:
 for line in (here.parent/(split+'.jsonl')).open():
  r=json.loads(line);used.update(map(norm,[r['observation'],r['question']]))
rows=[]
def add(k,i,x,q,o,y,shuffle=True):
 o=list(o)
 assert 2<=len(o)<=27 and len(o)==len(set(o)) and y in o
 if shuffle:rng.shuffle(o)
 rows.append(dict(task=k,id=i,observation=x,question=q,options=o,answer_index=o.index(y)))
for k,url in sources.items():
 f=src/(k+Path(url).suffix)
 if not f.exists():subprocess.run(['curl','-fsSL','https://huggingface.co/datasets/'+url,'-o',str(f)],check=True)
 data=list(map(json.loads,f.open())) if k=='sst5' else pq.read_table(f).to_pylist()
 ids=list(range(len(data)));rng.shuffle(ids);count=0
 for i in ids:
  r=data[i];sh=True
  if k in ['ai2_arc','commonsense_qa']:
   x=r['question'];q='Which choice best answers the question in the observation?'
   o=r['choices']['text'];y=o[r['choices']['label'].index(r['answerKey'])]
   if len(set(o))!=len(o):continue
   sh=False
  if k=='sst5':
   x=r['text'];q='What sentiment does the movie review express?'
   o=['very negative','negative','neutral','positive','very positive'];y=o[r['label']]
   assert y==r['label_text']
  if k=='boolq':
   x=r['passage'];q=r['question']+'?';o=['No','Yes'];y=o[int(r['answer'])]
  if k=='snli':
   if r['label']<0:continue
   x=r['premise'];q='Given only the observation, how should this claim be classified? '+r['hypothesis']
   o=['Entailed by the observation','Neither entailed nor contradicted','Contradicted by the observation'];y=o[r['label']]
  if norm(x) in used:continue
  used.add(norm(x));add(k,i,x,q,o,y,sh);count+=1
  if count==500:break
 assert count==500
for i in range(250):
 width,height=rng.sample(range(11,96),2)
 x=f'Panel {i+1} measures {width} mm wide and {height} mm high.'
 assert norm(x) not in used
 used.add(norm(x))
 codes=rng.sample(['Nef','Vul','Teg','Pim','Dax','Zor','Keb','Jut','Wex','Fom'],3)
 o=codes.copy();rng.shuffle(o)
 t=rng.randint(min(width,height)+1,max(width,height))
 u=rng.randint(max(width,height)+1,125)
 for dim,v in [('width',width),('height',height)]:
  q=f'Use only the {dim}. Assign {codes[0]} below {t} mm, {codes[1]} from {t} through {u-1} mm, and {codes[2]} at or above {u} mm. Which code applies?'
  add('new_rules',i,x,q,o,codes[int(v>=t)+int(v>=u)],False)
assert len(rows)==3000
for i in range(2500,3000,2):assert rows[i]['answer_index']!=rows[i+1]['answer_index']
def frozen(file,text):
 if file.exists():assert file.read_text()==text
 else:file.write_text(text)
frozen(src/'exam.jsonl',''.join(json.dumps(r)+'\n' for r in rows))
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
frozen(here/'freeze.json',json.dumps(dict(exam=sha(src/'exam.jsonl'),prompt=sha(here/'neutral.py'),sources=sources,primary='V2 minus V0 mean task accuracy, 95% paired bootstrap CI resampling groups within tasks. Success requires lower bound above zero and V2 mean at least 80%. V1 comparisons and ECE secondary.'),indent=2))
