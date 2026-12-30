"""Run python3 prepare.py [source.csv] in a fresh directory. Python standard library only."""
import csv, json, random, re, hashlib, sys, urllib.request
from pathlib import Path
from collections import defaultdict, Counter
rev = '430d1a89bd93bd1fa23c16f29dd53e73f0087443'
url = f'https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset/resolve/{rev}/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv'
src = Path(sys.argv[1]) if len(sys.argv)>1 else Path('bitext.csv')
if not src.exists() and len(sys.argv)==1:
    urllib.request.urlretrieve(url,src)
groups = defaultdict(list)
labels = {}
with src.open(encoding='utf-8-sig',newline='') as f:
    for row in csv.DictReader(f):
        text, label = row['instruction'].strip(),row['intent']
        assert text and label
        assert labels.setdefault(label,row['category'])==row['category']
        key = ' '.join(re.findall(r'\w+',text.casefold()))
        assert key
        groups[key].append(dict(text=text,intent=label))
by_label = defaultdict(list)
conflicts = []
for key,rows in groups.items():
    if len({x['intent'] for x in rows})>1:
        conflicts.append(rows)
    else:
        by_label[rows[0]['intent']].append(key)
rng = random.Random(42)
splits = {k:[] for k in ['train','validation','calibration','test']}
for label,keys in sorted(by_label.items()):
    rng.shuffle(keys)
    n = len(keys)//10
    for name,part in zip(splits,[keys[3*n:],keys[:n],keys[n:2*n],keys[2*n:3*n]]):
        splits[name].extend(part)
seen=set()
report={'source':url,'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'raw':sum(map(len,groups.values())),'conflicting_groups':len(conflicts),'categories':len(set(labels.values())),'intents':len(labels)}
for name,keys in splits.items():
    assert not seen.intersection(keys)
    seen.update(keys)
    rng.shuffle(keys)
    rows=[groups[k][0] for k in keys]
    counts=Counter(r['intent'] for r in rows)
    assert set(counts)==set(labels)
    Path(name+'.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    report[name]={'rows':len(rows),'minimum_per_intent':min(counts.values())}
assert len(seen)+len(conflicts)==len(groups)
for name,obj in [('labels',labels),('conflicts',conflicts),('report',report)]:
    Path(name+'.json').write_text(json.dumps(obj,indent=2,sort_keys=True))
print(report)
