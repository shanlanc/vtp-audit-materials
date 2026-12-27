"""Exp19 core: selection rules, positive/negative controls, DivPrune-specific attack, statistics.

Model-independent. Needs only torch + numpy. Run `python exp19_core.py` for the self-test
(CPU, a few seconds, synthetic features; it checks the code, not the scientific claim).

Names used in PREREG_exp19:
  KEY  : DivPrune rerun on CLEAN features with the key tokens forbidden (known positive).
  RND  : the same rerun with the forbidden mask moved elsewhere in the image (known negative).
  ALT  : Null-Alt exactly as in E1 (32 other start tokens, 5 closest swap counts) -- the ruler under test.
"""
from __future__ import annotations

import hashlib
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SEED = 42


def prereg_seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def swap_count(clean_sel: Sequence[int], sel: Sequence[int]) -> int:
    return len(set(clean_sel) - set(sel))


# ------------------------------------------------------------------ DivPrune
def cosine_dist(features: torch.Tensor) -> torch.Tensor:
    x = F.normalize(features.float(), dim=-1, eps=1e-12)
    return 1.0 - x @ x.T


def official_first(dist: torch.Tensor, allowed: Optional[torch.Tensor] = None) -> int:
    """Official start: argmax over tokens of the 2nd-smallest entry of their distance column."""
    s = torch.topk(dist, k=min(2, dist.shape[0]), dim=0, largest=False).values[-1]
    if allowed is not None:
        s = s.masked_fill(~allowed, -float("inf"))
    return int(torch.argmax(s).item())


@torch.no_grad()
def greedy_batch(dist: torch.Tensor, k: int, starts: Sequence[int],
                 banned: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Max-min greedy for several (start, banned mask) rows at once.

    banned: (B, N) bool or None. Returns (order (B,k), tau (B,)); tau = score of the last token picked.
    With banned=None this is identical to E1's build_divprune_alt_pool inner loop.
    """
    n, b, dev = dist.shape[0], len(starts), dist.device
    rows = torch.arange(b, device=dev)
    st = torch.as_tensor(list(starts), dtype=torch.long, device=dev)
    blocked = torch.zeros((b, n), dtype=torch.bool, device=dev) if banned is None else banned.clone().to(dev)
    if bool((n - blocked.sum(1) < k).any()):
        raise ValueError("too many forbidden tokens: fewer than k candidates left")
    if bool(blocked[rows, st].any()):
        raise ValueError("start token is forbidden")
    order = torch.empty((b, k), dtype=torch.long, device=dev)
    order[:, 0] = st
    blocked[rows, st] = True
    md = dist[st].clone()
    tau = torch.full((b,), float("inf"), device=dev)
    for s in range(1, k):
        sc = md.masked_fill(blocked, -float("inf"))
        val, nxt = sc.max(dim=1)
        order[:, s] = nxt
        tau = val
        blocked[rows, nxt] = True
        md = torch.minimum(md, dist[nxt])
    return order, tau


def divprune_select(features: torch.Tensor, k: int) -> List[int]:
    d = cosine_dist(features)
    return sorted(greedy_batch(d, k, [official_first(d)])[0][0].tolist())


# ------------------------------------------------------------------ Null-Alt (unchanged from E1)
def alt_pool(clean_features: torch.Tensor, k: int, model_kind: str, uid: str, n_cand: int = 32) -> List[List[int]]:
    d = cosine_dist(clean_features)
    n = d.shape[0]
    first = official_first(d)
    rng = np.random.default_rng(prereg_seed("E1", "alt_starts", model_kind, uid, n))   # same seed string as E1
    cands = [i for i in range(n) if i != first]
    starts = rng.choice(cands, size=min(n_cand, len(cands)), replace=False).tolist()
    out, seen = [], set()
    for row in torch.sort(greedy_batch(d, k, starts)[0], dim=1).values.tolist():
        if tuple(row) not in seen:
            seen.add(tuple(row))
            out.append(row)
    return out


def closest(pool: List[List[int]], clean_sel: Sequence[int], d: int, n: int = 5) -> Tuple[List[List[int]], List[int]]:
    """The n pool members whose swap count is closest to d (ties: pool order)."""
    sc = sorted(((abs(swap_count(clean_sel, s) - d), j) for j, s in enumerate(pool)))[:n]
    while len(sc) < n:
        sc.append(sc[-1])
    sols = [pool[j] for _, j in sc]
    return sols, [swap_count(clean_sel, s) for s in sols]


# ------------------------------------------------------------------ KEY / RND
def key_mask(importance: torch.Tensor, clean_sel: Sequence[int], m: int) -> torch.Tensor:
    """Forbid tokens from the most important down until m tokens of the clean selection are covered."""
    n = importance.shape[0]
    in_c = torch.zeros(n, dtype=torch.bool)
    in_c[list(clean_sel)] = True
    order = torch.argsort(importance.detach().float().cpu(), descending=True, stable=True)
    cum = in_c[order].long().cumsum(0)
    stop = int((cum >= m).nonzero()[0].item()) + 1
    mask = torch.zeros(n, dtype=torch.bool)
    mask[order[:stop]] = True
    return mask


def heldout_starts(clean_features: torch.Tensor, model_kind: str, uid: str, avoid: torch.Tensor,
                   n: int = 3, n_cand: int = 32) -> List[int]:
    """Start tokens that are not the official one, not among the 32 Null-Alt starts, and not forbidden."""
    N = clean_features.shape[0]
    first = official_first(cosine_dist(clean_features))
    cands = [i for i in range(N) if i != first]
    used = set(np.random.default_rng(prereg_seed("E1", "alt_starts", model_kind, uid, N))
               .choice(cands, size=min(n_cand, len(cands)), replace=False).tolist())
    free = [i for i in cands if i not in used and not bool(avoid[i])]
    return np.random.default_rng(prereg_seed("Exp19", "heldout", model_kind, uid)).permutation(free)[:n].tolist()


def ban_select(clean_features: torch.Tensor, k: int, mask: torch.Tensor, start: Optional[int] = None) -> List[int]:
    """DivPrune on clean features with `mask` forbidden. start=None: official rule among allowed tokens."""
    d = cosine_dist(clean_features)
    m = mask.to(d.device)
    st = official_first(d, ~m) if start is None else start
    return sorted(greedy_batch(d, k, [st], m[None])[0][0].tolist())


def key_draws(clean_features: torch.Tensor, k: int, mask: torch.Tensor, clean_sel: Sequence[int],
              alt: List[List[int]], starts: Sequence[int], n: int = 3) -> Tuple[List[int], List[List[int]]]:
    """KEY selections for the n starts whose swap count Null-Alt can match best (swap counts only, no answers)."""
    d = cosine_dist(clean_features)
    m = mask.to(d.device)[None].expand(len(starts), -1)
    sols = torch.sort(greedy_batch(d, k, starts, m)[0], dim=1).values.tolist()
    gap = []
    for j, s in enumerate(sols):
        dj = swap_count(clean_sel, s)
        gap.append((abs(float(np.mean(closest(alt, clean_sel, dj)[1])) - dj), j))
    pick = [j for _, j in sorted(gap)[:n]]
    return [starts[j] for j in pick], [sols[j] for j in pick]


def rnd_pool(clean_features: torch.Tensor, k: int, mask: torch.Tensor, clean_sel: Sequence[int],
             grid: Tuple[int, int, int], start: Optional[int] = None,
             max_overlap: float = 0.25, tol: float = 0.25) -> Tuple[List[List[int]], List[torch.Tensor]]:
    """All admissible translations of the forbidden mask (cyclic, within each tile and across tiles).

    Admissible: overlap with the key mask <= max_overlap of its size, and the number of clean-selected
    tokens it covers is within tol (at least +-1) of what the key mask covers. A given start must stay allowed.
    """
    t, h, w = grid
    n = t * h * w
    assert n == mask.shape[0]
    d = cosine_dist(clean_features)
    base = mask.view(t, h, w).cpu()
    in_c = torch.zeros(n, dtype=torch.bool)
    in_c[list(clean_sel)] = True
    size, cov = int(mask.sum()), int((mask.cpu() & in_c).sum())
    room = max(1, int(round(tol * cov)))
    masks = []
    for dt in range(t):
        for dy in range(h):
            for dx in range(w):
                if dt == dy == dx == 0:
                    continue
                q = torch.roll(base, (dt, dy, dx), (0, 1, 2)).reshape(-1)
                if start is not None and bool(q[start]):
                    continue
                if int((q & mask.cpu()).sum()) <= max_overlap * size and abs(int((q & in_c).sum()) - cov) <= room:
                    masks.append(q)
    if not masks:
        return [], []
    bm = torch.stack(masks).to(d.device)
    starts = [official_first(d, ~row) if start is None else start for row in bm]
    sols = torch.sort(greedy_batch(d, k, starts, bm)[0], dim=1).values.tolist()
    return sols, masks


def key_retention(sel: Sequence[int], clean_sel: Sequence[int], mask: torch.Tensor) -> float:
    """Share of the clean selection's key tokens that `sel` still keeps."""
    ks = {i for i in clean_sel if bool(mask[i])}
    return len(ks & set(sel)) / max(1, len(ks))


# ------------------------------------------------------------------ importance (needs the LVLM)
def grad_importance(forward_logits: Callable[[torch.Tensor], torch.Tensor], visual: torch.Tensor,
                    answer_ids: torch.Tensor) -> torch.Tensor:
    """|gradient x input| of the log-probability of the answer tokens.

    forward_logits(visual) must run the full model (no pruning, teacher-forced answer) and return the
    logits (T, V) that predict answer_ids (T,). Freeze all parameters first.
    """
    v = visual.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        lp = F.log_softmax(forward_logits(v).float(), dim=-1)
        obj = lp.gather(1, answer_ids.view(-1, 1)).sum()
        g, = torch.autograd.grad(obj, v)
    return (g.float() * v.detach().float()).sum(-1).abs()


# ------------------------------------------------------------------ DivPrune-specific attack
def attack_divprune(feature_fn: Callable[[torch.Tensor], torch.Tensor], px: torch.Tensor, clean_sel: Sequence[int],
                    target_sel: Sequence[int], mask: torch.Tensor, k: int, eps: float, steps: int = 100,
                    alpha: Optional[float] = None, d_cap: Optional[int] = None, w_keep: float = 1.0, w_feat: float = 1.0, margin: float = 0.05,
                    seed: int = 0, check_every: int = 1) -> Dict:
    """L_inf sign-gradient attack that makes the REAL DivPrune greedy drop the key tokens.

    px in [0,1]; feature_fn is differentiable and returns the (N, D) features DivPrune sees.
    DivPrune picks a token only while its distance to the kept set exceeds tau (the last pick's score).
      drop : pull each forbidden token to within (1-margin)*tau of an anchor (target selection, no key token)
      keep : hold target tokens at least (1+margin)*tau away from the other target tokens
      feat : keep the non-key features where they were (limits collateral swaps and damage to the full model)
    tau is re-read from the real greedy each step. The returned iterate is chosen by selection only
    (forbidden tokens still kept + swaps above d_cap, then swap count); answers are never consulted.
    d_cap: largest swap count the Null-Alt pool reaches for this image (keeps the comparison matched).
    """
    alpha = alpha or max(eps / 8, 1 / 255 / 2)
    dev = px.device
    with torch.no_grad():
        z0 = F.normalize(feature_fn(px).float(), dim=-1)
    mk = mask.to(dev)
    tgt = torch.tensor([i for i in target_sel if not bool(mask[i])], device=dev)
    ban = mk.nonzero().view(-1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    delta = ((torch.rand(px.shape, generator=g) * 2 - 1) * eps).to(dev)
    delta = (px + delta).clamp(0, 1) - px
    best, hist = None, []
    for s in range(steps + 1):
        delta.requires_grad_(True)
        with torch.enable_grad():
            z = F.normalize(feature_fn(px + delta).float(), dim=-1)
            dist = 1.0 - z @ z.T
            dd = dist.detach()
            order, tau = greedy_batch(dd, k, [official_first(dd)])
            tau = tau[0]
            sel = order[0].tolist()
            to_anchor = dist[ban][:, tgt].min(1).values
            l_drop = F.relu(to_anchor / tau - (1 - margin)).mean()
            tt = dist[tgt][:, tgt] + torch.eye(len(tgt), device=dev) * 10
            l_keep = F.relu((1 + margin) - tt.min(1).values / tau).mean()
            l_feat = (1 - (z * z0).sum(-1))[~mk].mean() / tau
            loss = l_drop + w_keep * l_keep + w_feat * l_feat
        if s % check_every == 0 or s == steps:
            rec = dict(step=s, keep_key=key_retention(sel, clean_sel, mask), d=swap_count(clean_sel, sel),
                       n_ban_kept=int(mk[sel].sum()), loss=float(loss.detach()))
            hist.append(rec)
            score = (rec["n_ban_kept"] + (max(0, rec["d"] - d_cap) if d_cap is not None else 0), rec["d"])
            if best is None or score < best["score"]:
                best = dict(score=score, sel=sorted(sel), adv=(px + delta).detach().clone(), **rec)
        if s == steps:
            break
        grad, = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta = (delta - alpha * grad.sign()).clamp(-eps, eps)
            delta = (px + delta).clamp(0, 1) - px
    best.pop("score")
    best["history"] = hist
    return best


# ------------------------------------------------------------------ statistics
def macro_boot(values: Dict[str, np.ndarray], bench: np.ndarray, cell: np.ndarray, cluster: np.ndarray,
               B: int = 2000, seed: int = SEED) -> Dict[str, Tuple[float, np.ndarray]]:
    """E1's estimator: equal-weight mean over cells; bootstrap image clusters within each benchmark.

    values: name -> per-pair failure (0..1; null arms already averaged over their draws).
    cell:   label of the (benchmark, shift family) cell. In stage B cell == bench.
    """
    rng = np.random.default_rng(seed)
    pts = {a: [] for a in values}
    reps = {a: [] for a in values}
    for b in sorted(set(bench)):
        ib = bench == b
        cl = sorted(set(cluster[ib]))
        pos = {c: i for i, c in enumerate(cl)}
        idx = rng.integers(0, len(cl), size=(B, len(cl)))
        for c in sorted(set(cell[ib])):
            m = ib & (cell == c)
            ci = np.array([pos[x] for x in cluster[m]])
            den = np.bincount(ci, minlength=len(cl)).astype(float)[idx].sum(1)
            for a, v in values.items():
                num = np.bincount(ci, weights=v[m], minlength=len(cl))[idx].sum(1)
                pts[a].append(v[m].mean())
                reps[a].append(np.divide(num, den, out=np.full(B, np.nan), where=den > 0))
    return {a: (float(np.mean(pts[a])), np.nanmean(np.stack(reps[a]), axis=0)) for a in values}


def diff_stats(res: Dict[str, Tuple[float, np.ndarray]], a: str, b: str) -> Dict[str, float]:
    """a - b in percentage points: 95% interval, 90% interval (for equivalence), one-sided p for > 0."""
    pt, bs = res[a][0] - res[b][0], res[a][1] - res[b][1]
    bs = bs[np.isfinite(bs)]
    q = np.percentile(bs, [2.5, 97.5, 5, 95]) * 100
    return dict(est=pt * 100, lo95=q[0], hi95=q[1], lo90=q[2], hi90=q[3],
                p_gt0=(int((bs <= 1e-12).sum()) + 1) / (len(bs) + 1), valid_B=len(bs))


def holm(p: Dict[str, float]) -> Dict[str, float]:
    out, run, m = {}, 0.0, len(p)
    for r, (k_, v) in enumerate(sorted(p.items(), key=lambda t: t[1])):
        run = min(1.0, max(run, (m - r) * v))
        out[k_] = run
    return out


# ------------------------------------------------------------------ self-test
def _self_test() -> None:
    torch.manual_seed(0)
    n, k, grid = 256, 64, (1, 16, 16)
    z = torch.randn(n, 48) + 1.5 * torch.randn(12, 48)[torch.arange(n) * 12 // n]

    # 1. reference greedy, written independently
    d = cosine_dist(z)
    s = torch.topk(d, 2, dim=0, largest=False).values[-1]
    ref = [int(s.argmax())]
    while len(ref) < k:
        md = d[ref].min(0).values.clone()
        md[ref] = -1
        ref.append(int(md.argmax()))
    c = divprune_select(z, k)
    assert c == sorted(ref), "greedy differs from the reference"

    # 2. masks and controls
    yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    imp = torch.exp(-(((yy - 5) ** 2 + (xx - 6) ** 2) / 8.0)).view(-1) + 0.01 * torch.rand(n)
    mask = key_mask(imp, c, 8)
    assert int(mask[c].sum()) == 8
    key = ban_select(z, k, mask)
    assert not any(bool(mask[i]) for i in key) and len(set(key)) == k
    assert ban_select(z, k, torch.zeros(n, dtype=torch.bool)) == c, "an empty mask must give the clean selection"
    pool, masks = rnd_pool(z, k, mask, c, grid)
    rnd, drnd = closest(pool, c, swap_count(c, key))
    alt, dalt = closest(alt_pool(z, k, "test", "u0"), c, swap_count(c, key))
    st = heldout_starts(z, "test", "u0", mask)
    assert len(set(st)) == 3 and not any(bool(mask[i]) for i in st)
    k2 = ban_select(z, k, mask, st[0])
    assert st[0] in k2 and not any(bool(mask[i]) for i in k2)
    ds, dq = key_draws(z, k, mask, c, alt_pool(z, k, "test", "u0"), heldout_starts(z, "test", "u0", mask, n=32))
    assert len(ds) == 3 and all(ban_select(z, k, mask, a) == q for a, q in zip(ds, dq))
    assert all(st[0] in q for q in rnd_pool(z, k, mask, c, grid, start=st[0])[0])
    assert key_retention(key, c, mask) == 0.0 and key_retention(c, c, mask) == 1.0
    print(f"d: KEY {swap_count(c, key)}  RND {drnd}  ALT {dalt}  (translations available: {len(pool)})")

    # 3. attack on a differentiable toy encoder
    W = torch.randn(48, 48) / 7
    px = torch.rand(n, 48)
    fn = lambda x: torch.tanh((x - 0.5) @ W * 4) + 0.3 * ((x - 0.5) @ W.T)
    c2 = divprune_select(fn(px), k)
    m2 = key_mask(imp, c2, 8)
    out = attack_divprune(fn, px, c2, ban_select(fn(px), k, m2), m2, k, eps=0.15, steps=150)
    assert float((out["adv"] - px).abs().max()) <= 0.15 + 1e-6 and 0 <= float(out["adv"].min()) and float(out["adv"].max()) <= 1
    assert divprune_select(fn(out["adv"]), k) == out["sel"], "stored selection must be reproducible"
    print(f"toy attack: key retention 1.00 -> {out['keep_key']:.2f}, d={out['d']}")
    assert out["keep_key"] < 0.5

    # 4. statistics: known difference is recovered, bootstrap is deterministic
    r = np.random.default_rng(1)
    N = 1200
    b = np.repeat(["a", "b"], N // 2)
    cl = np.array([f"{x}{i // 4}" for i, x in enumerate(b)])
    v = dict(x=(r.random(N) < .30).astype(float), y=(r.random(N) < .10).astype(float))
    s1 = diff_stats(macro_boot(v, b, b, cl), "x", "y")
    assert s1 == diff_stats(macro_boot(v, b, b, cl), "x", "y") and s1["lo95"] < 20 < s1["hi95"] + 3 and s1["p_gt0"] < .01
    assert holm(dict(a=.01, b=.04)) == dict(a=.02, b=.04)
    print("self-test OK")


if __name__ == "__main__":
    _self_test()
