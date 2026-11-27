"""Single-run trainer.

Key design: the dataset is uploaded to the GPU once as uint8 and augmentation is
done with GPU tensor ops, so a run is compute-bound rather than dataloader-bound.
This is what makes 10-model pools x 5 seeds feasible on a single 8GB laptop GPU.
"""
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from common import JsonlLogger, config_sha256, env_fingerprint, set_seed
from models import build_model
from spectral import spectral_snapshot


def rand_crop_flip(x, pad=4):
    """x: [B,C,H,W] float on GPU. Per-sample random crop + hflip, pure tensor ops.

    Note: torch.gather's output shape equals the *index* shape, so the height
    index must keep the full padded width, and the width index must be built on
    the already height-cropped tensor.
    """
    if pad > 0:
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    b, c, h, w = x.shape
    oh, ow = h - 2 * pad, w - 2 * pad
    device = x.device
    oy = torch.randint(0, 2 * pad + 1, (b,), device=device)
    ox = torch.randint(0, 2 * pad + 1, (b,), device=device)
    ar_h = torch.arange(oh, device=device)
    ar_w = torch.arange(ow, device=device)
    # height: (b, oh) -> (b,1,oh,1) -> (b,c,oh,w)  (constant along width)
    rows = (ar_h[None, :] + oy[:, None])[:, None, :, None].expand(b, c, oh, w)
    x = torch.gather(x, 2, rows)                     # [b,c,oh,w]
    # width: (b, ow) -> (b,1,1,ow) -> (b,c,oh,ow)   (constant along height)
    cols = (ar_w[None, :] + ox[:, None])[:, None, None, :].expand(b, c, oh, ow)
    x = torch.gather(x, 3, cols)                     # [b,c,oh,ow]
    flip = torch.rand(b, device=device) < 0.5
    if flip.any():
        x = torch.where(flip[:, None, None, None], torch.flip(x, dims=[3]), x)
    return x


def make_prep(meta, device):
    mean = torch.tensor(meta["mean"], device=device).view(1, -1, 1, 1)
    std = torch.tensor(meta["std"], device=device).view(1, -1, 1, 1)

    def prep(x):
        return (x.to(torch.float32) / 255.0 - mean) / std

    return prep


@torch.no_grad()
def evaluate(model, X, y, prep, bs=1024, collect=False):
    model.eval()
    loss_sum, correct, tot = 0.0, 0, 0
    bits = []
    for i in range(0, X.shape[0], bs):
        xb, yb = prep(X[i:i + bs]), y[i:i + bs]
        logits = model(xb)
        loss_sum += F.cross_entropy(logits, yb, reduction="sum").item()
        eq = (logits.argmax(1) == yb)
        correct += int(eq.sum().item())
        tot += yb.numel()
        if collect:
            bits.append(eq.cpu())
    if collect:
        return loss_sum / tot, correct / tot, torch.cat(bits).numpy()
    return loss_sum / tot, correct / tot


def lr_at(step, total_steps, base_lr, warmup_steps):
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * base_lr * (1.0 + math.cos(math.pi * min(1.0, p)))


def rank_at(epoch: int, sched):
    """sched: [[until_epoch, rank], ...]; rank of the first window that contains epoch."""
    if not sched:
        return None
    for until, rank in sched:
        if epoch <= until:
            return int(rank)
    return int(sched[-1][1])


def train_run(cfg: dict, data: dict, out_dir: Path, device, probe_n: int = 2000,
              log_every: int = 1, verbose: bool = False) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = JsonlLogger(out_dir / "metrics.jsonl")
    set_seed(cfg["seed"])
    meta = data["meta"]
    base_prep = make_prep(meta, device)
    use_cl = bool(cfg.get("channels_last", False))
    if use_cl:
        def prep(x):
            return base_prep(x).to(memory_format=torch.channels_last)
    else:
        prep = base_prep

    Xtr = data["Xtr"].to(device, non_blocking=True)
    ytr = data["ytr"].to(device, non_blocking=True)
    Xva = data["Xva"].to(device, non_blocking=True)
    yva = data["yva"].to(device, non_blocking=True)
    Xte = data["Xte"].to(device, non_blocking=True)
    yte = data["yte"].to(device, non_blocking=True)

    # fixed probe set for spectral metrics
    g = torch.Generator().manual_seed(1234)
    n_probe = min(probe_n, Xte.shape[0])
    probe_idx = torch.randperm(Xte.shape[0], generator=g)[:n_probe]
    X_probe = Xte[probe_idx]

    sched = cfg.get("proj_rank_schedule")
    init_rank = rank_at(1, sched)
    model = build_model(cfg["model"], meta["in_ch"], meta["n_classes"],
                        width=cfg.get("width", 1.0), depth=cfg.get("depth", "r14"),
                        img=meta["size"], proj_rank=init_rank,
                        proj_seed=int(cfg.get("proj_seed", 0))).to(device)
    if use_cl:
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters())

    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9,
                          weight_decay=cfg["wd"], nesterov=True)
    epochs = cfg["epochs"]
    bs = cfg["batch_size"]
    steps_per_epoch = max(1, Xtr.shape[0] // bs)
    total_steps = epochs * steps_per_epoch
    warmup = max(0, int(cfg.get("warmup_epochs", 3))) * steps_per_epoch
    ls = cfg.get("label_smoothing", 0.0)
    aug = cfg.get("aug", True)
    pad = 4
    step = 0
    t0 = time.time()
    val_bits = []

    for epoch in range(1, epochs + 1):
        if sched and hasattr(model, "set_rank"):
            model.set_rank(rank_at(epoch, sched))
        model.train()
        perm = torch.randperm(Xtr.shape[0], device=device)
        run_loss, seen, gnorm = 0.0, 0, 0.0
        for bi in range(steps_per_epoch):
            idx = perm[bi * bs:(bi + 1) * bs]
            if idx.numel() < 2:
                continue
            xb = prep(Xtr[idx])
            if aug:
                xb = rand_crop_flip(xb, pad)
            yb = ytr[idx]
            cur_lr = lr_at(step, total_steps, cfg["lr"], warmup)
            for gp in opt.param_groups:
                gp["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=ls)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run_loss += loss.item() * yb.numel()
            gnorm += float(gn)
            seen += yb.numel()
            step += 1

        if epoch % log_every == 0 or epoch == epochs:
            # only the validation split is observed online; test is reserved for
            # the final ranking ground truth (see DECISIONS L-04).
            va_loss, va_acc, va_bits = evaluate(model, Xva, yva, prep, collect=True)
            val_bits.append(va_bits)
            tr_loss, tr_acc = evaluate(model, Xtr[:4096], ytr[:4096], prep)
            spec = spectral_snapshot(model, X_probe, prep)
            row = dict(run_id=cfg["run_id"], epoch=epoch, step=step,
                       train_loss=run_loss / max(1, seen), train_acc_probe=tr_acc,
                       val_loss=va_loss, val_acc=va_acc,
                       grad_norm=gnorm / max(1, steps_per_epoch), lr=cur_lr,
                       wall=time.time() - t0, **spec)
            log.log(row)
            if verbose:
                print(f"  ep{epoch:03d} trL {row['train_loss']:.4f} vaL {va_loss:.4f} "
                      f"vaA {va_acc:.4f} d_eff {spec['deff']:.1f} t {row['wall']:.0f}s",
                      flush=True)

    te_loss, te_acc = evaluate(model, Xte, yte, prep)
    va_loss, va_acc, _ = evaluate(model, Xva, yva, prep, collect=True)
    spec = spectral_snapshot(model, X_probe, prep)
    if val_bits:
        import numpy as np
        np.save(out_dir / "val_correct.npy", np.stack(val_bits))
    np.save(out_dir / "probe_idx.npy", probe_idx.cpu().numpy())
    if "va_idx" in data:
        np.save(out_dir / "val_idx.npy", data["va_idx"].numpy())
    summary = dict(run_id=cfg["run_id"], cfg={k: v for k, v in cfg.items()},
                   config_sha256=config_sha256(cfg),
                   env=env_fingerprint(), split_seed=int(meta.get("split_seed", -1)),
                   probe_n=int(n_probe),
                   final_test_acc=te_acc, final_test_loss=te_loss,
                   final_val_acc=va_acc, final_val_loss=va_loss,
                   n_params=n_params, wall_sec=time.time() - t0, **spec)
    import json
    with open(out_dir / "final.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
