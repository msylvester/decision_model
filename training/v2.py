from train import split,root,read,sha,prompt
import json,re
def expanded():
    train,dev=split()
    p=root/'targeted'
    manifest=json.loads((p/'manifest.json').read_text())
    for key in ['train','test']:
        assert sha(p/(key+'.jsonl'))==manifest[key]['sha256']
    extra=read(p/'train.jsonl')
    def norm(r):return ' '.join(re.findall(r'\w+',r['observation'].casefold()))
    held=set()
    for f in ['choices/test','choices/calibration','choices/validation','evals/zero','targeted/test']:
        held.update(map(norm,read(root/(f+'.jsonl'))))
    held.update(map(norm,sum(dev.values(),[])))
    assert not held.intersection(map(norm,train))
    used=set(map(norm,train))|held
    for r in extra:
        assert norm(r) not in used
        used.add(norm(r))
        x={k:r[k] for k in ('observation','question','options')}
        assert prompt(r)==prompt(x) and 0<=r['answer_index']<len(r['options'])
        train.append(dict(x,answer_index=r['answer_index']))
    assert len(train)==23399
    return train,dev
if __name__=='__main__':
    train,dev=expanded()
    print(len(train),sum(map(len,dev.values())))
