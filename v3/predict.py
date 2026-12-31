"""Score JSON lines on CUDA with the selected V3 checkpoint."""

import sys
import json
from run import (
    AutoTokenizer,
    Gemma3ForConditionalGeneration,
    PeftModel,
    MODEL,
    REV,
    Path,
    PointerHead,
    encode,
    load_file,
    torch,
)


@torch.inference_mode()
def main(folder):
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
    model = (
        Gemma3ForConditionalGeneration.from_pretrained(
            MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    net = PeftModel.from_pretrained(model.model.language_model, folder).eval()
    head = PointerHead()
    head.load_state_dict(load_file(folder / "pointer.safetensors"))
    head.cuda().eval()
    for line in sys.stdin:
        r = json.loads(line)
        options = r["options"]
        if (
            not 2 <= len(options) <= 27
            or len(set(options)) != len(options)
            or not all(s.strip() for s in options)
        ):
            raise ValueError("Supply 2–27 distinct, nonempty text options")
        seq, pos = encode(tok, r)
        x = torch.tensor([seq], device="cuda")
        h = net(
            input_ids=x, attention_mask=torch.ones_like(x), use_cache=False
        ).last_hidden_state
        z = head(
            h,
            torch.tensor([len(seq) - 1], device="cuda"),
            torch.tensor([pos], device="cuda"),
        )
        print(json.dumps(dict(zip(options, z.softmax(-1)[0].tolist()))), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
