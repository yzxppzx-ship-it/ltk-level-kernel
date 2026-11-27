"""Spectral metrics of the learned representation (the d_eff side of the paper).

All metrics are computed on a fixed probe set at each logging step, from the
penultimate-layer features. Definitions are deliberately redundant so that a
reviewer's objection to one of them does not invalidate the finding.
"""
import torch


@torch.no_grad()
def embed_dataset(model, X, prep, bs=512):
    """Return float32 [N, D] penultimate features on the model's device."""
    model.eval()
    outs = []
    for i in range(0, X.shape[0], bs):
        outs.append(model.embed(prep(X[i:i + bs])).float())
    return torch.cat(outs, dim=0)


def spectrum_metrics(Fmat: torch.Tensor) -> dict:
    """Fmat: [N, D] features. Returns participation ratio, stable rank, 90% rank, etc."""
    F = Fmat.double()
    F = F - F.mean(dim=0, keepdim=True)
    n = F.shape[0]
    cov = (F.t() @ F) / n
    lam = torch.linalg.eigvalsh(cov).clamp_min(1e-12)
    total = lam.sum()
    pr = (total ** 2) / lam.pow(2).sum()          # participation ratio
    stable = lam.pow(2).sum() / lam.max().pow(2)   # stable rank
    p = lam / total
    cum = torch.cumsum(p.flip(0), dim=0)
    rank90 = int((cum < 0.90).sum().item()) + 1
    ent = float(-(p * p.log()).sum().item() / torch.log(torch.tensor(float(lam.numel()))))
    return dict(
        deff=float(pr.item()),
        stable_rank=float(stable.item()),
        rank90=rank90,
        log_lmax=float(lam.max().log().item()),
        log_lmin=float(lam.min().log().item()),
        cond=float((lam.max() / lam.min()).item()),
        spec_entropy=ent,
        feature_norm=float(F.norm(dim=1).mean().item()),
    )


@torch.no_grad()
def spectral_snapshot(model, X_probe, prep) -> dict:
    return spectrum_metrics(embed_dataset(model, X_probe, prep))
