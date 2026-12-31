"""Check the 3,000 synthetic labels independently from the rendered facts."""

import re
from collections import Counter
from exam import exam


def numbers(text):
    return [int(x) for x in re.findall(r"\d+", text)]


def answer(r):
    task = r["task"]
    x = numbers(r["observation"])
    q = numbers(r["question"])
    if task == "logic":
        level, repeat = q
        assert level == repeat and len(x) == 5 and level not in x
        odd = sum(v > level for v in x[:3]) in (1, 3)
        ok = odd and (x[3] - level) * (x[4] - level) > 0
    elif task == "domain":
        ok = x[0] % q[0] == 0
    elif task == "missing":
        if len(x) == 1:
            return "Unknown"
        ok = x[0] < x[1]
    else:
        ok = x[0] < q[0]
    return "Release" if ok else "Hold"


if __name__ == "__main__":
    data = exam()
    assert len(data) == 3000
    assert set(Counter(r["task"] for r in data).values()) == {500}
    assert len({(r["question"], r["observation"]) for r in data}) == len(data)
    assert len(set(r["pair"] for r in data)) == 1500
    for a, b in zip(data[::2], data[1::2]):
        assert a["pair"] == b["pair"] and a["options"] == b["options"]
        if a["task"] == "policy":
            assert a["observation"] == b["observation"]
        else:
            assert a["question"] == b["question"]
        assert (answer(a) == answer(b)) == (a["task"] == "irrelevant")
        for row in (a, b):
            assert row["options"][row["answer_index"]] == answer(row)
    print("Verified all 3,000 labels and 1,500 pair relationships")
