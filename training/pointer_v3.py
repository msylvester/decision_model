"""V3 option scoring. Use -1 for padded option positions."""

import torch
from torch import nn


class PointerHead(nn.Module):
    def __init__(self, width=2560, dim=256):
        super().__init__()
        self.query = nn.Linear(width, dim)
        self.option = nn.Linear(width, dim)

    def forward(self, hidden, query_pos, option_pos):
        rows = torch.arange(hidden.size(0), device=hidden.device)
        q = self.query(hidden[rows, query_pos].to(self.query.weight.dtype))
        k = self.option(hidden[rows[:, None], option_pos.clamp_min(0)].to(q.dtype))
        scores = (q[:, None].float() * k.float()).sum(-1) / q.size(-1) ** 0.5
        return scores.masked_fill(option_pos < 0, -torch.inf)


if __name__ == "__main__":
    torch.manual_seed(42)
    head = PointerHead()
    h = torch.randn(2, 12, 2560)
    q = torch.tensor([11, 10])
    p = torch.tensor([[4, 6, 8], [5, 7, -1]])
    z = head(h, q, p)
    assert z.softmax(-1)[1, 2] == 0
    torch.testing.assert_close(head(h, q, p.flip(1)), z.flip(1))
    nn.functional.cross_entropy(z, torch.tensor([2, 0])).backward()
    assert all(torch.isfinite(t.grad).all() for t in head.parameters())
    print("PASS", sum(t.numel() for t in head.parameters()))
