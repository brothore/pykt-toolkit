import sys
from pathlib import Path

import torch

from model import Opera, Questions

torch.manual_seed(42)
q = torch.randint(0, 20, (3, 7))
r = torch.randint(0, 2, q.shape)
for name in ["dkt", "dkvmn", "sakt", "akt", "simplekt"]:
    model = Opera(Questions(Path(sys.argv[1]), None, "id", 64), name).eval()
    logits = model(q, r)
    assert logits.shape == (3, 6)
    torch.nn.functional.binary_cross_entropy_with_logits(
        logits, r[:, 1:].float()
    ).backward()
    for i in range(1, 7):
        changed = r.clone()
        changed[:, i:] = 1 - r[:, i:]
        torch.testing.assert_close(logits[:, :i], model(q, changed)[:, :i])
    print(name, "PASS")
