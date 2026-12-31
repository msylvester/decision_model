"""End-to-end CPU check with a random miniature Gemma, without downloading weights."""

from tempfile import TemporaryDirectory
from transformers import Gemma3TextConfig, Gemma3TextModel
from run import (
    torch,
    adapt,
    PointerHead,
    batch,
    loss,
    forward,
    PeftModel,
    save_file,
    load_file,
    Path,
)

torch.manual_seed(42)
cfg = Gemma3TextConfig(
    vocab_size=100,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=8,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
)


def base():
    return Gemma3TextModel(cfg).requires_grad_(False)


net = base()
weights = {k: v.clone() for k, v in net.state_dict().items()}
net = adapt(net)
head = PointerHead(32, 16)
items = [
    (list(range(12)), [3, 5, 7], dict(options=["a", "b", "c"], answer_index=2)),
    (list(range(9)), [3, 5], dict(options=["d", "e"], target=[0.5, 0.5])),
]
x, mask, p, y = batch(items, "cpu")
opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), lr=0.001)
z = forward(net, head, x, mask, p)
assert z.softmax(1)[1, 2] == 0
l = loss(z, y)
l.backward()
for m in (head, net):
    assert any(t.grad is not None and t.grad.abs().sum() > 0 for t in m.parameters())
opt.step()
net.eval()
expected = forward(net, head, x, mask, p)
assert not torch.allclose(expected, z)
with TemporaryDirectory() as d:
    net.save_pretrained(d)
    save_file(head.state_dict(), Path(d) / "pointer.safetensors")
    fresh = base()
    fresh.load_state_dict(weights)
    loaded = PeftModel.from_pretrained(fresh, d).eval()
    pointer = PointerHead(32, 16)
    pointer.load_state_dict(load_file(Path(d) / "pointer.safetensors"))
    torch.testing.assert_close(forward(loaded, pointer, x, mask, p), expected)
print("PASS: gradients, padding, uniform targets and adapter/head reload")
