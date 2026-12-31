"""Fresh paired exam. No prompts from this file are training inputs."""

import random


def exam():
    rng = random.Random(73019)
    rows = []
    for task in [
        "logic",
        "counterfactual",
        "policy",
        "irrelevant",
        "missing",
        "domain",
    ]:
        for i, n in enumerate(rng.sample(range(12, 994), 250)):
            label = bool(rng.getrandbits(1))
            if task == "logic":
                bits = [rng.randrange(2) for _ in range(5)]
                bits[4] = bits[3]
                flip = rng.randrange(5)
                if flip >= 3:
                    bits[0] = 1 ^ bits[1] ^ bits[2]
                if label:
                    bits[flip] ^= 1
            choices = ["Hold", "Release"]
            cases = []
            if task == "missing":
                choices.append("Unknown")
            period = rng.randint(3, 9)
            for j in range(2):
                value = int(label ^ bool(j))
                rule = "Release if and only if the measured value is below the limit."
                state = f"Measured value {n}."
                if task == "logic":
                    # Five distinct leaves. Training trees have at most four.
                    if j:
                        bits[flip] ^= 1
                    a, b, c, d, e = bits
                    rule = f"Release exactly when an odd number of the first three readings exceed {n} AND readings four and five are on the same side of {n}."
                    state = "Readings in order: " + ", ".join(
                        str(n + 2 * v - 1) for v in bits
                    )
                    value = int((a + b + c) % 2 and d == e)
                elif task == "counterfactual":
                    rule += f" The limit is {n}."
                    state = (
                        f"Instrument reading. Measured value {n - 1 if value else n}."
                    )
                elif task == "policy":
                    rule += f" The limit is {n + value}."
                elif task == "irrelevant":
                    value = int(label)
                    rule += f" The limit is {n + value}."
                    state += f" Shipping cost is {n + (-3 if j else 3)} credits."
                elif task == "missing":
                    rule += " If the comparison cannot be determined, choose Unknown."
                    if value:
                        state += f" Limit {n + i % 2}."
                        value = i % 2
                    else:
                        value = 2
                else:
                    rule = f"A pulsar beacon opens a relay every {period} ticks starting at tick 0. Release only on an opening tick, and always release then."
                    state = f"Current tick {(10 * n + period) * period + 1 - value}."
                cases.append((state, rule, choices[value]))
            assert (cases[0][2] == cases[1][2]) == (task == "irrelevant")
            rng.shuffle(choices)
            rng.shuffle(cases)
            for state, rule, answer in cases:
                rows.append(
                    dict(
                        task=task,
                        pair=f"{task}-{i}",
                        observation=state,
                        question=rule + " Which action follows?",
                        options=choices,
                        answer_index=choices.index(answer),
                    )
                )
    return rows


if __name__ == "__main__":
    rows = exam()
    print(len(rows), len({(x["observation"], x["question"]) for x in rows}))
