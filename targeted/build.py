"""Controlled pairs for the six V1 confusion types. No model predictions used for labels."""
from pathlib import Path
import random,json,re,hashlib,collections
p=Path(__file__).resolve().parent
rng=random.Random(8431)
labels=json.loads((p.parent/'choices/options.json').read_text())
def norm(s):return ' '.join(re.findall(r'\w+',s.casefold()))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
used={norm(json.loads(s)['observation']) for f in ['mixed/train','choices/validation','choices/calibration','choices/test','evals/zero'] for s in (p.parent/(f+'.jsonl')).open()}
# training and test have disjoint sets of request clauses and context phrases
cases=[
('invoice','check_invoice','get_invoice',
'I have the bill open|I am going through my purchase records|The invoice just appeared in my account|I am reconciling the books|My accountant asked about the invoice|I found the invoice for my order|The billing page lists a new statement|I am looking at the invoice total',
'The finance team flagged this bill|I am preparing an expense claim|I have the invoice number handy|The vendor portal shows my latest invoice',
'Can you verify the amount on the invoice?|Please check whether the tax on this bill is right.|Is the total on the invoice correct?|Can you confirm the price on line two?|Did you calculate my invoice correctly?|Please verify the discount on my bill.|Could you check the billing details for errors?|Can you confirm whether the invoice includes shipping?',
'Could you email me a PDF of that invoice?|Send me a duplicate of the bill, please.|How do I download this invoice?|I need a paper copy of my invoice.|Please resend the invoice as an attachment.|Where can I print a copy of the bill?|Can you send that invoice again?|I need the actual invoice file for my records.',
'Do the figures on this invoice add up?|Please double-check the subtotal against the listed items.|Could someone validate the VAT shown on the invoice?|Is the company name on this bill accurate?',
'Could I have another original of that invoice for filing?|Where is the link to export the bill?|Please forward the itemized invoice to my bookkeeper.|I need that invoice in my inbox.'),
('contact','contact_customer_service','contact_human_agent',
'I have a warranty question|The help page is confusing|I need help with my purchase|The FAQ did not help|I have a service issue|I am trying to get assistance|I am on your website|My order needs attention',
'I am using the app|I need guidance on a return|I am away from home|The store is closed',
'What is the customer service email address?|Where is your support contact page?|How can I reach customer service?|What number do I dial for support?|Where is the general help desk form?|Which channels does support use?|How do I contact the service department?|Can you give me the support contact details?',
'Please put me through to a real person.|Can I talk to a live agent?|Transfer me to a human, please.|Get me someone other than a chatbot.|I want to speak to a person now.|Can a human take over this chat?|Please connect me with a live representative.|I want an actual person to respond.',
'Where do you list ways of contacting support?|What mailbox takes service inquiries?|Which link opens a customer care ticket?|Where can I find the help desk telephone number?',
'I am done with automated replies. Hand this to a person.|Can a staff member join our conversation?|Could you switch me from the bot to a human operator?|Let me talk directly to a member of your team.'),
('account','edit_account','switch_account',
'I have two accounts|I just signed in|My personal profile is open|I am on the account page|I also have a company login|My work profile is active|I use the same device for two profiles|I am signed into the app',
'My family shares a computer|The site remembered my business login|The profile menu is open|I can see both accounts',
'How can I edit the name on this profile?|I need to update my current account details.|Please change the phone number on this account.|Where can I change my profile photo?|Can I edit my username here?|How do I update my contact email?|I need to correct the surname on this profile.|Where do I change the details on this account?',
'How do I switch to my other account?|Please move me to the other login.|I want to use the second profile instead.|How do I sign in as my other user?|Let me open my other account instead.|How do I change which account is active?|Can I swap to the other profile?|I need to move between my two logins.',
'Please fix the spelling of my display name.|How do I revise the phone field for this user?|I need to amend the email stored in my profile.|Can I correct my birth date on this account?',
'Where is the account selector for changing users?|I want the other profile active without changing its details.|How do I get back into my alternate login?|Can I toggle between these accounts?'),
('refund','check_refund_policy','get_refund',
'The item arrived late|I bought this as a gift|The size is wrong|The box is unopened|The color is different|I paid by card|I bought the wrong item|The seal was broken',
'The item was on clearance|My purchase was a bundle|The warranty expired|I paid with a coupon',
'What are your refund rules?|How long do I have to qualify for a refund?|Can you explain who qualifies for a refund?|What conditions apply to getting money back?|What is the refund policy for this purchase?|Is a receipt required for a refund?|Am I eligible for a refund under your rules?|What is the deadline for requesting money back?',
'Please refund my purchase now.|I want my money back.|Can you issue a refund for this item?|Return the payment to my card, please.|I am requesting a full refund.|Please start the refund process for me.|I would like this purchase refunded.|Go ahead and reimburse me.',
'Would the refund window still be open?|Which exclusions apply to refunds on this item?|Do your terms allow cash back on this purchase?|Can you tell me the refund eligibility criteria?',
'Put the money back on my original payment method.|Please process the reimbursement today.|I would like you to reverse this purchase and pay me back.|Consider this my formal request for a refund.'),
('address','set_up_shipping_address','change_shipping_address',
'I am at checkout|I am in the delivery settings|My profile is open|I am ordering a gift|I have my postcode ready|I am placing an order|I am arranging delivery|I use your mobile app',
'The courier details screen is open|I am ordering supplies|I need delivery to my office|I have the street name ready',
'Where do I add my first shipping address?|The address book is empty. How do I add a destination?|I have no saved address. Where do I enter one?|Help me set up a delivery address from scratch.|How do I register my first delivery location?|No shipping address exists yet. Can I create one?|Please add the first address to my delivery profile.|How do I fill in a blank shipping address?',
'I need to replace my saved shipping address.|How do I edit the existing destination?|Please change the address on my current order.|Can I correct the street in the saved shipping address?|The delivery address is wrong. Please update it.|How do I overwrite the old shipping location?|I need to amend the apartment number for delivery.|Please replace the old delivery address with my new one.',
'There are no destinations listed. How do I create the first one?|Can I save a ship-to location for the very first time?|I have never stored an address here. Where do I begin?|Please help populate my empty list of delivery locations.',
'The saved postcode is obsolete. How do I fix it?|The order points to my former home. Reroute it to my new place.|Can I revise the destination already on file?|I put the wrong house number on my order. Can you amend it?'),
('feedback','review','complaint',
'My parcel was late|The product quality was poor|The packaging was torn|I had a bad experience|The item was disappointing|The parcel got wet|The instructions were confusing|The service was slow',
'The packaging was excessive|The product broke quickly|The box was crushed|The delivery was careless',
'Where can I post a review?|I want to rate this publicly.|How do I leave a star rating?|I would like to write a product review.|Where can I share my experience with other shoppers?|Let me submit a one-star review.|How do I publish my feedback on the product page?|I want to leave a negative review.',
'How can I file a formal complaint?|Please register my complaint.|I wish to lodge a grievance.|I want to open a complaint with management.|Please log this as an official complaint.|Where is the complaints form?|I need to report this to your complaints department.|Can you file a complaint about this for me?',
'Can I publish a warning for future buyers on the listing?|Where do I give this purchase two stars?|I want my rating visible next to the product.|How can other shoppers read my assessment?',
'Please start a formal grievance case.|Can management record my dissatisfaction as a complaint?|I want the complaints office to investigate.|Please give me a case number for my formal complaint.')]
audit={}
for split,total in [('train',1000),('test',250)]:
 rows=[];counts=collections.Counter()
 for j,(name,a,b,ct,ce,at,bt,ae,be) in enumerate(cases):
  test=split=='test'
  contexts=(ce if test else ct).split('|')
  left,right=[x.split('|') for x in ((ae,be) if test else (at,bt))]
  prefixes=(['Earlier this week','After speaking with the store','Back at my desk','Following up this morning'] if test else ['Today','This afternoon','This morning','After lunch','Just now','This evening','At the moment',''])
  variants=[(c,f) for c in contexts for f in prefixes]
  # Cycle through both sets so each side has distinct text for a given context.
  pool=[(c,f,left[k],right[(k+i)%len(right)]) for i,(c,f) in enumerate(variants) for k in range(len(left))]
  rng.shuffle(pool)
  for i in range(total//6+(j<total%6)):
   c,f,l,r=pool.pop()
   ctx=(f+', '+c[0].lower()+c[1:] if f and not c.startswith('I ') else (f+', '+c if f else c))
   ctx=ctx.replace(', i ', ', I ')
   q=rng.choice(['Which choice best describes what the customer wants done?','What is the customer trying to accomplish?'] if test else ['What does the customer want to do?','Which option best describes this request?','What is the customer asking for?'])
   n=[3,9,27][(i+j)%3]
   opts=[labels[a],labels[b]]+rng.sample([v for k,v in labels.items() if k not in [a,b]],n-2)
   rng.shuffle(opts)
   for phrase,target in [(l,a),(r,b)]:
    t=ctx+'. '+phrase
    assert norm(t) not in used,t
    used.add(norm(t))
    counts[name]+=1
    rows.append(dict(pair=f'{split}-{name}-{i}',observation=t,question=q,options=opts,answer_index=opts.index(labels[target])))
 rng.shuffle(rows);assert len(rows)==2*total
 path=p/(split+'.jsonl')
 text=''.join(json.dumps(r)+'\n' for r in rows)
 if path.exists():assert path.read_text()==text
 else:path.write_text(text)
 audit[split]=dict(rows=len(rows),counts=dict(counts),sha256=sha(path))
print(audit)
(p/'manifest.json').write_text(json.dumps(audit,indent=2))
