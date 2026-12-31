"""Single A100 entry point. PYTHONPATH=training python v3/run.py --help"""

import argparse
import json
import random
import time
from pathlib import Path
from gpu import (
    torch,
    nn,
    MODEL,
    REV,
    AutoTokenizer,
    Gemma3ForConditionalGeneration,
    PeftModel,
    adapt,
    score,
    SYMBOLS,
    sha,
    read,
)
from pointer_v3 import PointerHead
from prompt import prompt
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "freeze.json").read_text())


def rows(name):
    f = HERE / "runs" / (name + ".jsonl")
    assert sha(f) == LOCK[name]["sha256"], name
    return read(f)


def encode(tok, r, pointer=True, neutral=True):
    if pointer:
        text = f"Observation: {r['observation']}\nQuestion: {r['question']}\n"
        ends = []
        for o in r["options"]:
            text += "Option: " + o.strip() + "\n"
            ends.append(len(text) - 2)
        text += "Choose the best option."
    else:
        text = prompt(r)
        if neutral:
            text = text.replace("\nCustomer message: ", "\nObservation: ")
    rendered = tok.apply_chat_template(
        [dict(role="user", content=text)], tokenize=False, add_generation_prompt=True
    )
    if not pointer:
        return tok.encode(rendered, add_special_tokens=False), []
    start = rendered.index(text)
    tokens = tok(rendered, add_special_tokens=False)
    pos = [tokens.char_to_token(start + end) for end in ends]
    assert None not in pos and len(set(pos)) == len(ends)
    return tokens.input_ids, pos


def batch(items, device):
    n = max(len(seq) for seq, p, r in items)
    m = max(len(r["options"]) for seq, p, r in items)
    x = []
    mask = []
    opts = []
    targets = []
    for seq, p, r in items:
        x.append(seq + [0] * (n - len(seq)))
        mask.append([1] * len(seq) + [0] * (n - len(seq)))
        opts.append(p + [-1] * (m - len(p)))
        target = [0.0] * m
        if "target" in r:
            target[: len(r["target"])] = r["target"]
        else:
            target[r["answer_index"]] = 1.0
        targets.append(target)
    return [torch.tensor(t, device=device) for t in (x, mask, opts, targets)]


def forward(net, head, x, mask, opts):
    h = net(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
    return head(h, mask.sum(1) - 1, opts)


def loss(z, y):
    return -(z.log_softmax(-1).masked_fill(y == 0, 0) * y).sum(-1).mean()


def groups(data, limit, cap, rng=None):
    ordered = sorted(data, key=lambda t: len(t[0]))
    batches = []
    i = 0
    while i < len(ordered):
        j = min(i + cap, len(ordered))
        while j > i + 1 and len(ordered[j - 1][0]) * (j - i) > limit:
            j -= 1
        batches.append(ordered[i:j])
        i = j
    if rng:
        rng.shuffle(batches)
    return batches


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["train", "base", "v2", "v3"])
    a.add_argument("out", type=Path)
    a.add_argument("--adapter", type=Path)
    a.add_argument("--epochs", type=int, default=3)
    args = a.parse_args()
    torch.manual_seed(42)
    rng = random.Random(42)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    ptr = args.mode in ("train", "v3")

    def pack(name):
        items = [
            (*encode(tok, r, ptr, name in ("reasoning", "transfer")), r)
            for r in rows(name)
        ]
        print(name, len(items), "max tokens", max(len(t[0]) for t in items), flush=True)
        return items

    model = (
        Gemma3ForConditionalGeneration.from_pretrained(
            MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .requires_grad_(False)
        .to("cuda")
    )
    net = model.model.language_model
    head = PointerHead().cuda()
    if args.mode == "train":
        net = adapt(net)
    elif args.mode != "base":
        net = PeftModel.from_pretrained(net, args.adapter)
        if ptr:
            head.load_state_dict(load_file(args.adapter / "pointer.safetensors"))
    ids = torch.tensor(
        [tok.encode(s, add_special_tokens=False)[0] for s in SYMBOLS], device="cuda"
    )

    @torch.inference_mode()
    def evaluate(data, name):
        net.eval()
        head.eval()
        predicted = {}
        for b in groups(data, 6000, 16):
            x, mask, p, y = batch(b, "cuda")
            if ptr:
                z = forward(net, head, x, mask, p)
            else:
                n = torch.tensor([len(t[2]["options"]) for t in b], device="cuda")
                z = score(net, model.lm_head, ids, x, mask, n)
            for (_, _, r), probs in zip(b, z.softmax(-1).tolist()):
                predicted[id(r)] = probs[: len(r["options"])]
        correct = 0
        with (out / (name + ".jsonl")).open("x") as f:
            for _, _, r in data:
                prob = predicted[id(r)]
                assert abs(sum(prob) - 1) < 1e-4
                ok = prob.index(max(prob)) == r["answer_index"]
                correct += ok
                print(json.dumps(dict(correct=ok, p=prob)), file=f)
        print(name, correct, len(data), correct / len(data), flush=True)
        return correct / len(data)

    if args.mode != "train":
        for name in ["reasoning", "transfer", "bitext", "mixed", "targeted"]:
            evaluate(pack(name), name)
        return
    data = pack("train")
    dev = pack("dev")
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [dict(params=params, lr=5e-6), dict(params=head.parameters(), lr=1e-4)]
    )
    best = -1
    for epoch in range(1, args.epochs + 1):
        net.train()
        head.train()
        rng.shuffle(data)
        start = time.monotonic()
        batches = groups(data, 3200, 8, rng)
        for step, b in enumerate(batches, 1):
            x, mask, p, y = batch(b, "cuda")
            opt.zero_grad(set_to_none=True)
            val = loss(forward(net, head, x, mask, p), y)
            val.backward()
            nn.utils.clip_grad_norm_(
                params + list(head.parameters()), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if step % 100 == 0 or step == 1:
                print(
                    epoch,
                    step,
                    len(batches),
                    val.item(),
                    round(time.monotonic() - start),
                    flush=True,
                )
        dest = out / f"epoch-{epoch}"
        net.save_pretrained(dest)
        save_file(head.state_dict(), dest / "pointer.safetensors")
        acc = evaluate(dev, f"dev-{epoch}")
        if acc > best:
            best = acc
            (out / "selected").write_text(dest.name)


if __name__ == "__main__":
    main()
