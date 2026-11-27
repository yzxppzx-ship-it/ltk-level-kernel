"""an earlier round supplementary pools: architecture heterogeneity and capacity.

Reviewers asked whether the rank-one/level-kernel finding is an artefact of one
architecture family and one width range.  These two pools are trained with the same
protocol (40 epochs, 6 seeds, same pipeline) and differ only in the pool composition:

  hetero8  four ResNet and four ViT configurations, so architecture is varied *within*
           the pool.  The configurations are chosen to be distinct from the ``cross`` and
           ``vit`` pools (no run is retrained twice).
  wide8    eight ResNet configurations spanning width 0.6-2.0 and depth r14/r20, with the
           learning rate and augmentation varied at the extremes; capacity is the main axis.

They are deliberately NOT added to the four-pool analysis constants: every existing table
must keep its current n.  exp/arch_replication.py reads them by name from a separate run
root (results/runs_r13), so they cannot change any paper macro.
"""

# Architecture-heterogeneous pool: 4 ResNet + 4 ViT configurations, none duplicated from
# the existing cross/vit pools.
HETERO8 = [
    # ResNet half (widths 0.75-2.0, depth r14/r20)
    dict(lr=5e-3, wd=5e-4,  aug=False, width=0.75, depth="r14", warmup_epochs=0),
    dict(lr=2e-4, wd=5e-4,  aug=True,  width=1.25, depth="r14", warmup_epochs=3),
    dict(lr=1e-3, wd=1e-3,  aug=True,  width=2.0,  depth="r14", warmup_epochs=3),
    dict(lr=4e-3, wd=1e-2,  aug=False, width=0.75, depth="r14", warmup_epochs=0),
    # ViT half (learning-rate / weight-decay / warmup combinations not in the vit pool)
    dict(model="vit", lr=5e-3, wd=0.0,  aug=False, warmup_epochs=0),
    dict(model="vit", lr=5e-4, wd=5e-4, aug=False, warmup_epochs=0),
    dict(model="vit", lr=2e-3, wd=1e-3, aug=True,  warmup_epochs=3),
    dict(model="vit", lr=5e-3, wd=5e-4, aug=True,  warmup_epochs=0),
]

# Capacity-dominated pool: eight ResNets varying width and depth, with lr/aug varied at the
# extremes.  No configuration duplicates an existing cross/sep2 run.
WIDE8 = [
    dict(lr=1e-3, wd=5e-4,  aug=True,  width=0.6,  depth="r14", warmup_epochs=3),
    dict(lr=1e-3, wd=5e-4,  aug=True,  width=0.8,  depth="r14", warmup_epochs=3),
    dict(lr=2e-3, wd=5e-4,  aug=True,  width=1.0,  depth="r14", warmup_epochs=3),
    dict(lr=1e-3, wd=5e-4,  aug=True,  width=1.25, depth="r14", warmup_epochs=3),
    dict(lr=2e-3, wd=5e-4,  aug=True,  width=1.5,  depth="r14", warmup_epochs=3),
    dict(lr=2e-3, wd=5e-4,  aug=True,  width=2.0,  depth="r14", warmup_epochs=3),
    dict(lr=5e-4, wd=5e-4,  aug=True,  width=1.0,  depth="r20", warmup_epochs=3),
    dict(lr=5e-3, wd=5e-4,  aug=False, width=1.5,  depth="r14", warmup_epochs=0),
]
