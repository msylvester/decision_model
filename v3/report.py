"""Compare saved predictions on the frozen splits. Requires numpy."""

import json
import sys
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MODELS = ["base", "v2", "v3"]


def read(p):
    return list(map(json.loads, p.read_text().splitlines()))


def compare(folder):
    scores = defaultdict(dict)
    pairs = defaultdict(list)
    lock = json.loads((HERE / "freeze.json").read_text())
    for suite in ["reasoning", "transfer", "mixed", "bitext", "targeted"]:
        src = HERE / "runs" / (suite + ".jsonl")
        assert hashlib.sha256(src.read_bytes()).hexdigest() == lock[suite]["sha256"]
        rows = read(src)
        predictions = [read(folder / m / src.name) for m in MODELS]
        by_task = defaultdict(list)
        rotations = defaultdict(list)
        for i, r in enumerate(rows):
            correct = []
            answers = []
            for pred in predictions:
                p = pred[i]["p"]
                assert (
                    len(p) == len(r["options"])
                    and min(p) >= 0
                    and abs(sum(p) - 1) < 1e-4
                )
                choice = int(np.argmax(p))
                correct.append(choice == r["answer_index"])
                assert correct[-1] == pred[i]["correct"]
                answers.append(r["options"][choice])
            task = r.get("suite") if suite == "mixed" else r.get("task", suite)
            by_task[task].append(correct)
            if suite == "reasoning":
                pairs[(task, r["pair"])].append(correct)
            if task == "E05":
                rotations[r["group"]].append(answers)
        assert all(len(p) == len(rows) for p in predictions)
        for task, v in by_task.items():
            scores[suite][task] = np.mean(v, axis=0).tolist()
        scores[suite]["overall"] = np.mean(
            [[p["correct"] for p in pred] for pred in predictions], axis=1
        ).tolist()
        if rotations:
            assert len(rotations) == 100 and all(
                len(v) == 5 for v in rotations.values()
            )
            scores[suite]["stable"] = np.mean(
                [[len(set(a)) == 1 for a in zip(*v)] for v in rotations.values()],
                axis=0,
            ).tolist()
        if suite == "reasoning":
            for j, name in enumerate(MODELS):
                prob = np.array([max(p["p"]) for p in predictions[j]])
                ok = np.array([p["correct"] for p in predictions[j]])
                bins = np.minimum((10 * prob).astype(int), 9)
                scores[suite].setdefault("ece", []).append(
                    float(
                        np.abs(np.bincount(bins, weights=prob - ok)).sum() / len(rows)
                    )
                )
    assert len(pairs) == 1500 and all(len(v) == 2 for v in pairs.values())
    scores["reasoning"]["both"] = np.mean(
        [np.all(v, axis=0) for v in pairs.values()], axis=0
    ).tolist()
    for task in sorted({k[0] for k in pairs}):
        scores["pairs"][task] = np.mean(
            [np.all(v, axis=0) for k, v in pairs.items() if k[0] == task], axis=0
        ).tolist()
    avg = np.mean(
        [scores["mixed"][k] for k in ["E01", "E02", "E03", "E04"]]
        + [scores[k]["overall"] for k in ["bitext", "targeted"]],
        axis=0,
    )
    scores["classification_mean"] = avg.tolist()
    rng = np.random.default_rng(42)
    draws = np.zeros(10000)
    for task in sorted({k[0] for k in pairs}):
        a = np.array([v for k, v in pairs.items() if k[0] == task], dtype=float).mean(
            axis=1
        )
        assert len(a) == 250
        diff = a[:, 2] - a[:, 0]
        draws += rng.choice(diff, size=(len(draws), len(diff))).mean(axis=1) / 6
    low, high = np.quantile(draws, [0.025, 0.975])
    scores["reasoning_delta_ci"] = [float(low), float(high)]
    base, _, v3 = scores["reasoning"]["overall"]
    scores["checks"] = dict(
        reasoning=v3 >= 0.80,
        gain=v3 - base >= 0.05 - 1e-10,
        positive_interval=bool(low > 0),
        transfer=scores["transfer"]["overall"][2] >= 0.60,
        retention=bool(avg[2] >= avg[1] - 0.01),
    )
    return dict(scores)


if __name__ == "__main__":
    print(json.dumps(compare(Path(sys.argv[1])), indent=2))
