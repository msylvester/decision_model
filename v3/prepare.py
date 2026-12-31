"""Materialize and verify the exact V3 splits before renting hardware."""

import json
import re
import sys
from pathlib import Path
from exam import exam
from v2 import expanded
from train import read, root, sha

here = Path(__file__).resolve().parent
out = here / "runs"
out.mkdir(exist_ok=True)
train, dev = expanded()
extra = read(out / "kev.jsonl")
assert len(extra) == 10001
train += extra
transfer = Path(sys.argv[1])
assert sha(transfer) == json.loads((root / "transfer/freeze.json").read_text())["exam"]
tests = {
    "reasoning": exam(),
    "transfer": read(transfer),
    "bitext": read(root / "choices/test.jsonl"),
    "mixed": read(root / "evals/zero.jsonl"),
    "targeted": read(root / "targeted/test.jsonl"),
}


def key(r):
    return tuple(
        " ".join(re.findall(r"\w+", r[k].casefold()))
        for k in ("observation", "question")
    )


held = {key(r) for group in [*tests.values(), *dev.values()] for r in group}
assert len(set(map(key, tests["reasoning"]))) == 3000
assert not held.intersection(map(key, train))
manifest = {}
for name, rows in dict(train=train, dev=sum(dev.values(), []), **tests).items():
    path = out / (name + ".jsonl")
    with path.open("w") as f:
        for r in rows:
            n = len(r["options"])
            assert 2 <= n <= 27 and len(set(r["options"])) == n
            if "target" in r:
                assert (
                    name == "train"
                    and len(r["target"]) == n
                    and abs(sum(r["target"]) - 1) < 1e-6
                )
            else:
                assert 0 <= r["answer_index"] < n
            print(json.dumps(r, ensure_ascii=False, sort_keys=True), file=f)
    manifest[name] = {"count": len(rows), "sha256": sha(path)}
lock = here / "freeze.json"
if lock.exists():
    assert json.loads(lock.read_text()) == manifest
else:
    lock.write_text(json.dumps(manifest, indent=2) + "\n")
print({k: v["count"] for k, v in manifest.items()})
