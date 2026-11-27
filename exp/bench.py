"""One-epoch timing benchmark for the training loop (speed only, not science)."""
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import load_dataset  # noqa: E402
from models import build_model  # noqa: E402
from train import make_prep, rand_crop_flip  # noqa: E402


def run_epoch(model, Xtr, ytr, prep, bs, use_cl):
    model.train()
    perm = torch.randperm(Xtr.shape[0], device=Xtr.device)
    steps = Xtr.shape[0] // bs
    opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, nesterov=True)
    t0 = time.time()
    for bi in range(steps):
        idx = perm[bi * bs:(bi + 1) * bs]
        xb = rand_crop_flip(prep(Xtr[idx]))
        yb = ytr[idx]
        if use_cl:
            xb = xb.to(memory_format=torch.channels_last)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(xb), yb)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    return time.time() - t0


def main():
    data = load_dataset("cifar10", max_train=20000)
    dev = torch.device("cuda")
    prep = make_prep(data["meta"], dev)
    Xtr = data["Xtr"].to(dev)
    ytr = data["ytr"].to(dev)
    print(f"n_train={Xtr.shape[0]}", flush=True)
    for bs, use_cl in [(256, False), (256, True), (512, False), (512, True)]:
        model = build_model("resnet", 3, 10, width=1.0, depth="r14").to(dev)
        if use_cl:
            model = model.to(memory_format=torch.channels_last)
        run_epoch(model, Xtr[:2048], ytr[:2048], prep, bs, use_cl)  # warmup
        t = run_epoch(model, Xtr, ytr, prep, bs, use_cl)
        steps = Xtr.shape[0] // bs
        print(f"bs={bs:4d} channels_last={use_cl!s:5s} epoch={t:6.2f}s "
              f"step={1000*t/steps:5.1f}ms", flush=True)


if __name__ == "__main__":
    main()
