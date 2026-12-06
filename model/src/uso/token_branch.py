"""Constrained token branching over the compact head's candidate scores."""

from collections import defaultdict

import torch

END = -1
NULL = -2


def paths(tokenizer, values, *, render=str):
    # Canonical typed values determine the emitted token sequence. Null and
    # termination are distinct from every ordinary tokenizer ID.
    unique = list(dict.fromkeys(v for v in values if v is not None))
    ids = (
        tokenizer([render(v) for v in unique], add_special_tokens=False)["input_ids"]
        if unique
        else []
    )
    lookup = {v: tuple(seq) + (END,) for v, seq in zip(unique, ids, strict=True)}
    lookup[None] = (NULL, END)
    return [lookup[v] for v in values]


def gold_branches(sequences, target_index):
    """Child partitions at every gold-prefix position, including END."""
    active = list(range(len(sequences)))
    result = []
    for depth, token in enumerate(sequences[target_index]):
        groups = defaultdict(list)
        for i in active:
            groups[sequences[i][depth]].append(i)
        active = groups.pop(token)
        result.append([active, *groups.values()])
    return result


def shortlist_loss(scores, plans, k, *, weighted_pairs=False):
    """Mean per-field token loss. Include gold when outside the top k."""
    if k < 1:
        raise ValueError("k must be positive")
    sources = []
    groups = []
    positions = []
    children = []
    owners = []
    width = 1
    for i, plan in enumerate(plans):
        for partition in plan:
            owners.append(i)
            width = max(width, len(partition))
            for j, indices in enumerate(partition):
                group = len(positions)
                positions.append(len(owners) - 1)
                children.append(j)
                sources.extend(i * scores.size(1) + idx for idx in indices)
                groups.extend([group] * len(indices))
    dev = scores.device

    def ids(x):
        return torch.tensor(x, device=dev, dtype=torch.long)

    group = ids(groups)
    selected = scores.flatten()[ids(sources)]
    maxima = selected.new_full((len(positions),), -torch.inf).scatter_reduce_(
        0, group, selected.detach(), reduce="amax"
    )
    mass = selected.new_zeros(len(positions)).scatter_add_(
        0, group, (selected - maxima[group]).exp()
    )
    logmass = maxima + mass.log()
    table = selected.new_full((len(owners), width), -torch.inf)
    table[ids(positions), ids(children)] = logmass
    # Gold is column zero. Keep up to k predicted children plus a missed gold.
    top = table.detach().topk(min(k, width), dim=1).indices
    mask = torch.zeros_like(table, dtype=torch.bool).scatter_(1, top, True)
    mask[:, 0] = True
    if weighted_pairs:
        # Compare gold to each shortlisted rival. Normalize detached rival
        # probabilities so a difficult alternative receives more weight.
        mask[:, 0] = False
        rivals = table.masked_fill(~mask, -torch.inf)
        has_rival = rivals.isfinite().any(1, keepdim=True)
        weights = rivals.detach().masked_fill(~has_rival, 0).softmax(1)
        costs = torch.nn.functional.softplus(rivals - table[:, :1])
        nll = (weights * costs).sum(1)
    else:
        nll = table.masked_fill(~mask, -torch.inf).logsumexp(1) - table[:, 0]
    owner = ids(owners)
    return scores.new_zeros(len(plans)).scatter_add_(0, owner, nll) / owner.bincount(
        minlength=len(plans)
    ).clamp_min(1)


def beam_value(sequences, values, probs, k):
    """Expand legal tokens and retain k paths by cumulative probability mass."""
    if k < 1:
        raise ValueError("k must be positive")
    active = [(1.0, False, list(range(len(values))))]
    depth = 0
    while not active[0][1]:
        options = []
        for mass, done, indices in active:
            if done:
                options.append((mass, True, indices))
                continue
            groups = defaultdict(list)
            for i in indices:
                groups[sequences[i][depth]].append(i)
            children = [
                (sum(probs[i] for i in group), token == END, group)
                for token, group in groups.items()
            ]
            options.extend(sorted(children, key=lambda h: -h[0])[:k])
        active = sorted(options, key=lambda h: -h[0])[:k]
        depth += 1
    result = defaultdict(float)
    for i in active[0][2]:
        result[values[i]] += probs[i]
    return max(result, key=result.get)
