"""Reference objectives for the published adapters.

Pass logits from a complete update. For gradient accumulation split the
summed losses using the same global denominators before adding gradients.
The span target functions are adapted from Anagram (see notices/Anagram-MIT.txt).
"""
import math

import numpy as np
import torch.nn.functional as F

IGNORE = -100


def window_targets(gold, tallies):
    """Span order is human, assisted, generated. Tallies count characters per token."""
    counts = tallies.sum(axis=0, dtype=np.int64)
    total = counts.sum()
    share = round(14 * (counts[2] + 0.5 * counts[1]) / total) if total else IGNORE
    votes = np.bincount(gold[gold >= 0], minlength=3)
    n = votes.sum()
    mixed = int(100 * (n - votes.max()) > 15 * n) if n else IGNORE
    return share, mixed


def cosine(update, total, warmup_fraction):
    warmup = max(1, round(warmup_fraction * total))
    progress = min(1.0, (update - warmup) / max(1, total - warmup))
    if update < warmup:
        return (update + 1) / warmup
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


def _mean(logits, target):
    cost = F.cross_entropy(logits.flatten(0, -2), target.flatten(),
                           ignore_index=IGNORE, reduction="sum")
    return cost / (target != IGNORE).sum().clamp_min(1)


def span_loss(share_logits, shares, token_logits=None, labels=None, mix_logits=None, mixed=None):
    """Stage one uses share only. Later stages add second-copy token and mixture losses."""
    loss = _mean(share_logits, shares)
    if all(x is None for x in (token_logits, labels, mix_logits, mixed)):
        return loss
    if any(x is None for x in (token_logits, labels, mix_logits, mixed)):
        raise ValueError("Both token and mixture logits and targets are required")
    loss = loss + _mean(token_logits, labels)
    return loss + _mean(mix_logits, mixed)


def document_loss(logits, truth, token_logits=None, tags=None, sizes=None, batch_size=32):
    """Per-document loss. Token logits have shape [B, T, 3]. Sizes exclude end and pad."""
    ce = F.cross_entropy(logits, truth, reduction="sum") / batch_size
    if token_logits is None and tags is None and sizes is None:
        return ce
    if token_logits is None or tags is None or sizes is None:
        raise ValueError("Supply token logits, aligned targets and content lengths together")
    cost = F.cross_entropy(token_logits.transpose(1, 2), tags, ignore_index=IGNORE, reduction="none")
    token = (cost.sum(1) / sizes).sum() / batch_size
    return ce + 0.2 * token


def crop_loss(logits, pairs_per_update=6):
    """One draft, its edit and optionally a shared excerpt. Sum over six pairs per update."""
    if logits.shape not in ((2, 3), (3, 3)):
        raise ValueError("Expected two or three rows of document logits")
    margin = logits[:, 2] - logits[:, 0]
    rank = F.softplus(1 + margin[0] - margin[1]) / pairs_per_update
    gold = margin.new_tensor([0.0, 1.0, 0.0][:len(margin)])
    binary = F.binary_cross_entropy_with_logits(margin, gold) / pairs_per_update
    return 0.2 * rank + 0.1 * binary
