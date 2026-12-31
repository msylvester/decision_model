"""Run with PYTHONPATH set to the pinned Kev checkout."""

from pathlib import Path
import json
import random
import subprocess
from kev import composition, contrastive
from scripts import build_night2_data as night, build_hard_v1 as hard

out = Path(__file__).resolve().parent / "runs"
out.mkdir(exist_ok=True)
repo = Path(composition.__file__).resolve().parents[1]
assert (
    subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    == "87c385c7e2c4cf6e4464c9aab2ed3da198ab486b"
)
families = "return_window spend_threshold age_eligibility quantity_limit warranty_claim sla_response late_fee volume_discount".split()
trees = dict(enumerate(composition.sample_trees(60, 314), 1))
trees = {f"tree{i}": t for i, t in trees.items()}
groups = {
    "policy": contrastive.generate(56, 314, families)[0],
    "logic": composition.generate(7, 314, styles=(0, 1, 2, 3), trees=trees),
    "dates": night.dates_file(150),
    "evidence": night.unknowable_file(15),
    "skills": hard.build_split("train", 6000, set()),
}
held = {
    json.loads(line)["_meta"].get("text_sha256")
    for suite in ["v4/transfer-v4", "v9/transfer-v9", "v7/decision-v7"]
    for split in ["development", "test"]
    for line in (repo / "evals" / suite / (split + ".jsonl")).read_text().splitlines()
}
groups["evidence"] = [
    r for r in groups["evidence"] if r["_meta"].get("text_sha256") not in held
]
rng = random.Random(314)
with (out / "kev.jsonl").open("w") as f:
    for source, records in groups.items():
        print(source, len(records))
        for r in records:
            q = rng.choice(list(r["questions"].values()))
            state = r["state"]
            obs = (
                state
                if isinstance(state, str)
                else json.dumps(state, ensure_ascii=False, default=str)
            )
            if q["type"] == "noul":
                opts = {"false": "No", "true": "Yes"}
            elif q["type"] == "score":
                opts = {str(i): v for i, v in enumerate(q["criteria"])}
            else:
                assert q["type"] == "choice", q
                opts = {k: v or k for k, v in q["criteria"].items()}
            keys = list(opts)
            rng.shuffle(keys)
            options = [opts[k] for k in keys]
            assert len(set(options)) == len(keys) >= 2, q
            row = dict(
                source=source,
                observation=obs,
                question=q["instructions"],
                options=options,
            )
            if "target" in q:
                row["target"] = [q["target"][k] for k in keys]
            else:
                key = (
                    str(q["label"]).lower() if q["type"] == "noul" else str(q["label"])
                )
                row["answer_index"] = keys.index(key)
            print(json.dumps(row, ensure_ascii=False), file=f)
assert sum(map(len, groups.values())) == 10001
