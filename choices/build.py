"""Run with Python 3.9+ and the prepared Bitext directory as argument."""
import json,random,re,sys
from collections import Counter
from pathlib import Path

src=Path(sys.argv[1])
out=Path(__file__).resolve().parent
rng=random.Random(42)
# Each row is a shared menu of competing intents. Three rows form a broader menu.
groups=[
 ['get_refund','track_refund','check_refund_policy'],
 ['check_invoice','get_invoice','check_payment_methods'],
 ['payment_issue','check_cancellation_fee','cancel_order'],
 ['place_order','change_order','track_order'],
 ['set_up_shipping_address','change_shipping_address','delivery_options'],
 ['delivery_period','contact_customer_service','contact_human_agent'],
 ['create_account','registration_problems','recover_password'],
 ['edit_account','delete_account','switch_account'],
 ['newsletter_subscription','review','complaint']]
names="""Request a refund
Track an existing refund
Check the refund policy
Check an invoice
Get a copy of an invoice
Check accepted payment methods
Report a payment problem
Check cancellation fees
Cancel an order
Place an order
Change an order
Track an order
Set up a shipping address
Change a shipping address
Check delivery options
Check delivery time
Contact customer service
Speak to a human agent
Create an account
Report trouble registering
Recover a password
Edit an account
Delete an account
Switch accounts
Manage a newsletter subscription
Leave a review
Make a complaint""".splitlines()
ids=sum(groups,[])
labels=dict(zip(ids,names))
assert len(set(names))==len(ids)==len(labels)==27 and set(ids)==set(json.loads((src/'labels.json').read_text()))
questions=[
 "What does the customer want to do?",
 "Which option best describes this request?",
 "What is the main reason for this message?",
 "Which intent best matches the customer's words?",
 "What is the customer asking for?",
 "Which choice captures the purpose of this message?",
 "Select the closest match for the customer's goal.",
 "Which task does this person need help with?"
]
def save(name,obj):
    (out/name).write_text(json.dumps(obj,indent=2)+'\n')
save('options.json',labels)
seen=set()
report={}
for split in ['train','validation','calibration','test']:
    rows=[json.loads(line) for line in (src/(split+'.jsonl')).open()]
    counts=Counter()
    positions={k:Counter() for k in [3,9,27]}
    wording=Counter()
    pool=questions[6:] if split=='test' else questions[:6]
    with (out/(split+'.jsonl')).open('w') as f:
        for row in rows:
            text,y=row['text'],row['intent']
            key=' '.join(re.findall(r'\w+',text.casefold()))
            assert key not in seen
            seen.add(key)
            k=rng.choice([3,9,27])
            start=ids.index(y)//k*k
            opts=[labels[t] for t in ids[start:start+k]]
            # Mix shared menus with uniformly sampled alternatives.
            if k < 27 and rng.random() < .5:
                opts=[labels[y]]+rng.sample([labels[t] for t in ids if t!=y],k-1)
            rng.shuffle(opts)
            q=rng.choice(pool)
            i=opts.index(labels[y])
            example=dict(observation=text,question=q,options=opts,answer_index=i)
            f.write(json.dumps(example)+'\n')
            counts[k]+=1
            positions[k][i]+=1
            wording[q]+=1
    assert set(wording)==set(pool)
    report[split]=dict(rows=len(rows),menu_sizes=dict(counts),questions=dict(wording),
                       answer_positions={k:[c[j] for j in range(k)] for k,c in positions.items()})
    # Re-read the serialized output and validate it against the original labels.
    with (out/(split+'.jsonl')).open() as f:
        for row in rows:
            rec=json.loads(next(f))
            opts=rec['options']
            assert len(opts)==len(set(opts)) and set(opts)<=set(names)
            assert rec['observation']==row['text'] and rec['question'] in pool
            assert opts[rec['answer_index']]==labels[row['intent']]
        assert not f.read()
assert len(seen)==24072
save('audit.json',report)
print(len(seen),'unique messages verified')
