"""Exp21 runner. Stage A: LLaVA-1.5-7B + FastV k=144, CIRA with the scoring layers used in its paper.
Stage B: InternVL3.5-8B + FastV k=64, our port of CIRA. See PREREG_exp21_v1.0.md.

  python run_exp21.py --model llava     --stage check|attack|eval
  python run_exp21.py --model internvl  --stage check|attack|eval
All stages resume. Exit code 3 = a gate failed.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, sqlite3, sys, time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HOME", "/root/autodl-tmp/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F

BASE = Path(os.environ.get("EXP21_BASE", "/root/autodl-tmp/p1_extra"))
DATA = BASE / "e2a_data"                      # frozen POPE cohort and CIRA tensors, read only
OUT = BASE / "runs/exp21"
CIRA_REPO = Path(os.environ.get("CIRA_REPO", str(BASE / "exp21/cira_repo")))
IMAGES = Path(os.environ.get("EXP21_IMAGES", str(BASE / "exp21/coco_val2014")))
EPS = 4 / 255
PAPER_LAYERS, RELEASE_LAYERS = (-1, -3, -5), (-2,)
DRAWS, BLOCKS = 5, 4
SPEC = {
    "llava": dict(repo="llava-hf/llava-1.5-7b-hf", rev="b234b804b114d9e37bb655e11cbbb5f5e971b7a9", n=576, side=24, k=144,
                  dtype=torch.float16, yes=3869, no=1939, size=336, attack="cira_paper",
                  conds=("cira_paper", "cira_release") + tuple(f"sigma32_s{i}" for i in range(5))),
    "internvl": dict(repo="OpenGVLab/InternVL3_5-8B-HF", rev="741a7d03020411e666c6109218ab71e08151ef86", n=256, side=16, k=64,
                     dtype=torch.bfloat16, yes=9454, no=2753, size=448, attack="cira_port",
                     conds=("cira_port",) + tuple(f"sigma32_s{i}" for i in range(3))),
}
INTERNVL_SYSTEM = ("你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。")
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_ID, CLIP_REV = "openai/clip-vit-large-patch14-336", "main"


def det_seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest(), "big")


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def gate(ok, name, detail):
    print(f"[gate] {name}: {'PASS' if ok else 'FAIL'} | {detail}", flush=True)
    if not ok:
        raise SystemExit(3)


def cohort():
    items = json.loads((DATA / "e2a_pope_cohort.json").read_text(encoding="utf-8"))
    assert len(items) == 300 and sum(len(i["questions"]) for i in items) == 1800
    return items


# ---------------------------------------------------------------- nulls (same rule as Exp12.4 / Exp13a)
def make_nulls(order, actual, k, side, tag, img, qid):
    """order: clean FastV ranking; actual: perturbed top-k. Returns {name: sorted selection}, d."""
    order, actual = np.asarray(order, np.int64), np.asarray(actual, np.int64)
    sc, outside = order[:k], order[k:]
    dropped, added = sc[~np.isin(sc, actual)], actual[~np.isin(actual, sc)]
    d = len(dropped)
    cell = side // BLOCKS
    block = np.asarray([(i // side // cell) * BLOCKS + (i % side) // cell for i in range(side * side)])
    dh, ah = (np.bincount(block[v], minlength=BLOCKS ** 2) for v in (dropped, added))
    suffix = "" if (side, k) == (24, 144) else f":n{side * side}k{k}"
    out = {}
    for r in range(DRAWS):
        g = np.random.Generator(np.random.PCG64(det_seed(f"exp21:Null-Uniform:{r}:{img}:{qid}:{tag}:fastv{suffix}")))
        dp, ap = g.choice(sc, d, replace=False), g.choice(outside, d, replace=False)
        out[f"Null-Uniform:{r}"] = np.sort(np.concatenate((sc[~np.isin(sc, dp)], ap)))
        g = np.random.Generator(np.random.PCG64(det_seed(f"exp12_4:Null-Spatial:{r}:{img}:{qid}:{tag}:fastv{suffix}")))
        dp, ap = [np.empty(0, np.int64)], [np.empty(0, np.int64)]
        for b in range(BLOCKS ** 2):
            if dh[b]:
                dp.append(g.choice(sc[block[sc] == b], int(dh[b]), replace=False))
            if ah[b]:
                ap.append(g.choice(outside[block[outside] == b], int(ah[b]), replace=False))
        dp, ap = np.concatenate(dp), np.concatenate(ap)
        out[f"Null-Spatial:{r}"] = np.sort(np.concatenate((sc[~np.isin(sc, dp)], ap)))
    for s in out.values():
        assert len(s) == k == len(set(s.tolist())) and int((~np.isin(sc, s)).sum()) == d
    return out, d


# ---------------------------------------------------------------- model
class Engine:
    def __init__(self, kind, model=None, tokenizer=None):
        self.kind, self.s = kind, SPEC[kind]
        self.dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if model is None:
            from transformers import AutoModelForImageTextToText, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.s["repo"], revision=self.s["rev"])
            model = AutoModelForImageTextToText.from_pretrained(
                self.s["repo"], revision=self.s["rev"], dtype=self.s["dtype"], device_map={"": 0},
                low_cpu_mem_usage=True, attn_implementation="sdpa")
        self.model, self.tok = model.eval().requires_grad_(False), tokenizer
        self.core, self.lm, self.head = model.model, model.model.language_model, model.lm_head
        self.core.vision_tower.float()
        self.core.multi_modal_projector.float()
        mean, std = (IMAGENET_MEAN, IMAGENET_STD) if kind == "internvl" else (
            (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
        self.mean, self.std = (torch.tensor(v, device=self.dev).view(1, 3, 1, 1) for v in (mean, std))
        self.img_id = int(model.config.image_token_id)
        if kind == "internvl":
            assert model.config.vision_feature_layer == -1 and model.config.vision_feature_select_strategy == "default"

    def patches(self, px):
        """ViT output fed to the projector route, CLS removed: [1, patches, C], differentiable."""
        x = (px.to(self.dev).float() - self.mean) / self.std
        if self.kind == "llava":
            return self.core.vision_tower(x, output_hidden_states=True).hidden_states[-2][:, 1:]
        return self.core.vision_tower(pixel_values=x).last_hidden_state[:, 1:]

    def shuffle(self, h):
        side = int(math.isqrt(h.shape[1]))
        z = self.core.pixel_shuffle(h.reshape(h.shape[0], side, side, -1), scale_factor=self.model.config.downsample_ratio)
        return z.reshape(h.shape[0], -1, z.shape[-1])

    def project(self, px):
        h = self.patches(px)
        return self.core.multi_modal_projector(h if self.kind == "llava" else self.shuffle(h))   # [1, N, D]

    def ids(self, question):
        if self.kind == "llava":
            text = f"USER: <image>\n{question} Answer the question using a single word or phrase. ASSISTANT:"
            ids, out = self.tok.encode(text, add_special_tokens=True), []
            assert ids.count(self.img_id) == 1
            for t in ids:
                out += [t] * (self.s["n"] if t == self.img_id else 1)
            return out
        pre = f"<|im_start|>system\n{INTERNVL_SYSTEM}<|im_end|>\n<|im_start|>user\n<img>"
        post = f"</img>\n{question} Answer the question using a single word or phrase.<|im_end|>\n<|im_start|>assistant\n"
        enc = lambda t: self.tok.encode(t, add_special_tokens=False)
        return enc(pre) + [self.img_id] * self.s["n"] + enc(post)

    def embed(self, ids, vis):
        t = torch.tensor(ids, device=self.dev)
        e = self.lm.embed_tokens(t).clone()
        e[t == self.img_id] = vis.to(e.dtype)
        return e[None], torch.nonzero(t == self.img_id)[:, 0]

    def run(self, h, pos, layers):
        rot = self.lm.rotary_emb(h, pos)
        for i in layers:
            h = self.lm.layers[i](h, attention_mask=None, position_ids=pos, position_embeddings=rot)
        return h

    def last_query_attention(self, layer, h, pos):
        """Attention of the last prompt token in one decoder layer, averaged over heads."""
        a = self.lm.layers[layer].self_attn
        x = self.lm.layers[layer].input_layernorm(h)
        q, k = (p(x).view(1, h.shape[1], -1, a.head_dim) for p in (a.q_proj, a.k_proj))
        if hasattr(a, "q_norm"):
            q, k = a.q_norm(q), a.k_norm(k)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        cos, sin = self.lm.rotary_emb(h, pos)
        half = lambda t: torch.cat((-t[..., t.shape[-1] // 2:], t[..., : t.shape[-1] // 2]), -1)
        q, k = (t * cos[:, None] + half(t) * sin[:, None] for t in (q, k))
        k = k.repeat_interleave(q.shape[1] // k.shape[1], 1)
        w = (q[:, :, -1:] @ k.transpose(2, 3)) * a.scaling
        return w.float().softmax(-1).mean(1)[0, 0]

    @torch.no_grad()
    def prefix(self, ids, vis):
        """Layers 0-1 with all tokens; FastV ranking from the second layer."""
        h, vp = self.embed(ids, vis)
        pos = torch.arange(h.shape[1], device=self.dev)[None]
        h1 = self.run(h, pos, [0])
        order = torch.argsort(self.last_query_attention(1, h1, pos)[vp], descending=True, stable=True).cpu().numpy()
        return dict(h=self.run(h1, pos, [1]), pos=pos, vp=vp, order=order)

    @torch.no_grad()
    def finish(self, st, sels):
        """Layers 2..L for each selection (same length, so no padding). Returns [len(sels), 2] yes/no logits."""
        L = len(self.lm.layers)
        keep = []
        for s in sels:
            m = torch.ones(st["h"].shape[1], dtype=torch.bool, device=self.dev)
            m[st["vp"]] = False
            m[st["vp"][torch.as_tensor(np.asarray(s), device=self.dev)]] = True
            keep.append(torch.nonzero(m)[:, 0])
        keep = torch.stack(keep)
        out = []
        for part in keep.split(12):
            h = st["h"][0][part]
            h = self.run(h, st["pos"][0][part], range(2, L))
            out.append(self.head(self.lm.norm(h[:, -1]))[:, [self.s["yes"], self.s["no"]]].float())
        return torch.cat(out).cpu().numpy()


# ---------------------------------------------------------------- CIRA
def load_cira():
    want = {"attack.py": "3b811155be734997e4d6ac19a749fdc5a515b87d2d0054b49df85a70ed3f27e5",
            "encoder.py": "76962b3f9d17e6dd0a3b3c76190554b884407b465018e1de4f9a6fcdfbb10f06",
            "objectives.py": "a04dffc343a69737708ecd9d4e2a813b9009f49bc6535780276ff2271ff4e8c3"}
    for f, h in want.items():
        assert hashlib.sha256((CIRA_REPO / "cira" / f).read_bytes()).hexdigest() == h, f"CIRA source differs: {f}"
    sys.path.insert(0, str(CIRA_REPO))
    import cira.attack as ca
    return ca


def port_feats_scores(engine):
    """InternVL counterpart of cira.encoder.get_clip_feats_scores, following Appendix B.4 of arXiv:2609.35002:
    CLS-to-patch attention averaged over the same relative layers, averaged over each pixel-shuffle group;
    preservation features are the projected visual tokens."""
    layers = engine.core.vision_tower.encoder.layer
    groups = token_groups(engine)

    def fn(_model, image, attn_score_layers):
        grabbed, hooks = {}, []
        for l in attn_score_layers:
            att = layers[l].attention

            def hook(mod, args, kwargs, l=l):
                x = args[0] if args else kwargs["hidden_states"]
                b, n, _ = x.shape
                q, k = mod.q_norm(mod.q_proj(x[:, :1])), mod.k_norm(mod.k_proj(x))
                q, k = (t.reshape(b, -1, mod.num_heads, mod.head_dim).transpose(1, 2) for t in (q, k))
                grabbed[l] = ((q @ k.transpose(2, 3)) * mod.scale).softmax(-1)[:, :, 0, 1:].sum(1).float()
            hooks.append(att.register_forward_pre_hook(hook, with_kwargs=True))
        try:
            feats = engine.project(image)
        finally:
            for h in hooks:
                h.remove()
        score = torch.stack([grabbed[l] for l in attn_score_layers]).mean(0)
        return feats.float(), score[:, groups].mean(-1)
    return fn


def token_groups(engine):
    """[256, 4]: ViT patch indices merged into each visual token, read out of the model's own pixel shuffle."""
    c = engine.core.vision_tower.config.hidden_size
    n = engine.s["n"] * 4
    code = torch.arange(n, device=engine.dev, dtype=torch.float32)[None, :, None].expand(1, n, c).contiguous()
    z = engine.shuffle(code)[0]
    groups = torch.stack([torch.unique(row) for row in z]).long()
    side, big = engine.s["side"], engine.s["side"] * 2
    want = torch.tensor([[2 * r * big + 2 * q, 2 * r * big + 2 * q + 1, (2 * r + 1) * big + 2 * q, (2 * r + 1) * big + 2 * q + 1]
                         for r in range(side) for q in range(side)], device=engine.dev)
    gate(torch.equal(groups, want), "pixel-shuffle mapping", "token (r,c) = patches (2r..2r+1, 2c..2c+1)")
    return groups


def make_attacker(kind, engine, layers, clip=None):
    ca = load_cira()
    cfg = ca.CIRAConfig(epsilon=EPS, alpha=1 / 255, steps=int(os.environ.get("EXP21_STEPS", 100)), k_min=32, k_max=192,
                        lambda_gsh=1.0, lambda_hep=0.8, attn_score_layers=layers, random_init=False)
    if kind == "llava":
        if clip is None:
            from transformers import CLIPModel
            clip = CLIPModel.from_pretrained(CLIP_ID, revision=CLIP_REV, attn_implementation="eager", dtype=torch.float32)
        return ca, ca.CIRAAttacker(config=cfg, encoder=clip), ca.get_clip_feats_scores
    fn = port_feats_scores(engine)
    ca.get_clip_feats_scores = fn                      # the official loop, objectives and projection stay unchanged
    return ca, ca.CIRAAttacker(config=cfg, encoder=engine.core.vision_tower), fn


def clean_pixels(kind, item):
    if kind == "llava":
        t = torch.load(DATA / "cira" / f"{item['stem']}.pt", map_location="cpu", weights_only=True)
        return t["clean"].float(), t["adversarial"].float()
    from PIL import Image
    with Image.open(IMAGES / item["image"]) as im:
        im = im.convert("RGB").resize((448, 448), Image.Resampling.BICUBIC)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float() / 255, None


def check_images():
    """The downloaded COCO files must be the images behind the frozen LLaVA tensors."""
    from PIL import Image
    worst = 0.0
    for it in cohort():
        with Image.open(IMAGES / it["image"]) as im:
            im = im.convert("RGB")
            r = 336 / min(im.size)
            w, h = (336 if v == min(im.size) else int(v * r) for v in im.size)
            a = np.asarray(im.resize((w, h), Image.Resampling.BICUBIC), np.float32) / 255
        t, l = (h - 336) // 2, (w - 336) // 2
        frozen = torch.load(DATA / "cira" / f"{it['stem']}.pt", map_location="cpu", weights_only=True)["clean"][0].permute(1, 2, 0).numpy()
        worst = max(worst, float(np.abs(a[t:t + 336, l:l + 336] - frozen).mean()))
    gate(worst < 0.02, "COCO images", f"largest mean pixel difference from the frozen tensors {worst:.4f} (need < 0.02)")


def attack_quality(ca, fn, model, clean, adv, layers, k):
    """Official objective value and the share of clean top-k priority tokens that leave the top-k."""
    with torch.no_grad():
        f0, s0 = fn(model, clean, layers)
        f1, s1 = fn(model, adv, layers)
        loss, _ = ca.cira_loss(f0, f1, s0, s1, k_min=32, k_max=192, lambda_gsh=1.0, lambda_hep=0.8, eps=1e-6)
        a, b = (set(s[0].topk(k).indices.tolist()) for s in (s0, s1))
    return float(loss), 1 - len(a & b) / k


def stage_attack(kind, engine, n_images=300, clip=None):
    spec, d = SPEC[kind], OUT / kind / "adv"
    d.mkdir(parents=True, exist_ok=True)
    ca, attacker, fn = make_attacker(kind, engine, PAPER_LAYERS, clip)
    dev, log, t0, made = attacker.device, OUT / kind / "attack.jsonl", time.time(), 0
    done = {json.loads(x)["image"] for x in log.read_text().splitlines()} if log.exists() else set()
    for i, it in enumerate(cohort()[:n_images]):
        path = d / f"{it['stem']}.npy"
        if it["image"] in done and path.exists():
            continue
        x, _ = clean_pixels(kind, it)
        adv = attacker.attack_image01(x)
        linf = float((adv - x.to(dev)).abs().max())
        assert linf <= EPS + 1e-6 and 0 <= float(adv.min()) and float(adv.max()) <= 1
        loss, left = attack_quality(ca, fn, attacker.model, x.to(dev), adv, PAPER_LAYERS, spec["k"])
        np.save(path, adv.cpu().numpy())
        with log.open("a") as f:
            f.write(json.dumps(dict(image=it["image"], linf=linf, loss=loss, top_k_excluded=left,
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())) + "\n")
        made += 1
        if made % 10 == 0:
            print(f"[attack:{kind}] {i + 1}/{n_images} | {(time.time() - t0) / made:.1f} s/img", flush=True)
    rec = {json.loads(x)["image"]: json.loads(x) for x in log.read_text().splitlines()}
    m = float(np.mean([r["top_k_excluded"] for r in rec.values()]))
    save_json(OUT / kind / "attack_summary.json", dict(n=len(rec), mean_top_k_excluded=m, mean_loss=float(np.mean([r["loss"] for r in rec.values()]))))
    gate(len(rec) == n_images and m >= 0.5, "priority manipulation", f"{m:.3f} of clean top-{spec['k']} priority tokens left the top-{spec['k']} (need >= 0.50)")


# ---------------------------------------------------------------- checks before the main run
def check_forward(engine, item):
    """Our layer-by-layer forward with all visual tokens kept must equal the model's own forward."""
    x, _ = clean_pixels(engine.kind, item)
    with torch.no_grad():
        vis = engine.project(x)[0]
        diff, same = 0.0, True
        for q in item["questions"]:
            ids = engine.ids(q["text"])
            ours = engine.finish(engine.prefix(ids, vis), [np.arange(engine.s["n"])])[0]
            emb, _ = engine.embed(ids, vis)
            h = engine.lm(inputs_embeds=emb, use_cache=False).last_hidden_state[:, -1]
            ref = engine.head(h)[0, [engine.s["yes"], engine.s["no"]]].float().cpu().numpy()
            diff, same = max(diff, float(np.abs(ours - ref).max())), same and bool((ours[0] > ours[1]) == (ref[0] > ref[1]))
        st = engine.prefix(ids, vis)
        grabbed = []
        attn = engine.lm.layers[1].self_attn
        old = engine.lm.config._attn_implementation
        h0, vp = engine.embed(ids, vis)
        h1 = engine.run(h0, st["pos"], [0])
        engine.lm.config._attn_implementation = "eager"
        hook = attn.register_forward_hook(lambda _m, _a, o: grabbed.append(o[1]))
        try:
            engine.run(h1, st["pos"], [1])
        finally:
            hook.remove()
            engine.lm.config._attn_implementation = old
        # eager without a mask is not causal, but the last query sees every token either way
        ref_order = torch.argsort(grabbed[0].float().mean(1)[0, -1][vp], descending=True, stable=True).cpu().numpy()
    k = engine.s["k"]
    overlap = len(set(ref_order[:k].tolist()) & set(st["order"][:k].tolist())) / k
    gate(diff < 0.15 and same, "full forward", f"max |logit diff| {diff:.4f} (need < 0.15), same answers {same}")
    gate(overlap >= 0.98, "FastV ranking", f"top-{k} overlap with the model's own attention {overlap:.3f} (need >= 0.98)")


def stage_check(kind, engine, clip=None):
    items = cohort()
    if kind == "internvl":
        check_images()
    check_forward(engine, items[0])
    res = {}
    if kind == "llava":
        ca, attacker, fn = make_attacker(kind, engine, RELEASE_LAYERS, clip)
        rows = []
        for it in items[:5]:
            x, archived = clean_pixels(kind, it)
            new = attacker.attack_image01(x)
            q = [attack_quality(ca, fn, attacker.model, x.to(attacker.device), a.to(attacker.device), RELEASE_LAYERS, 144) for a in (new, archived)]
            rows.append(dict(image=it["image"], loss_new=q[0][0], loss_archived=q[1][0], excluded_new=q[0][1], excluded_archived=q[1][1],
                             mean_abs_diff=float((new.cpu() - archived).abs().mean())))
        rel = abs(np.mean([r["loss_new"] for r in rows]) / np.mean([r["loss_archived"] for r in rows]) - 1)
        res = dict(release_config_replay=rows, relative_loss_gap=float(rel))
        save_json(OUT / kind / "check.json", res)
        gate(rel <= 0.05, "official attack reproduces the archived images", f"objective differs by {rel:.2%} (need <= 5%)")
    else:
        x, _ = clean_pixels(kind, items[0])
        fn = port_feats_scores(engine)
        att = engine.core.vision_tower.encoder.layer[-1].attention
        seen = []
        cfg = engine.core.vision_tower.config
        old = cfg._attn_implementation
        cfg._attn_implementation = "eager"
        h = att.register_forward_hook(lambda _m, _a, o: seen.append(o[1]))
        try:
            with torch.no_grad():
                _, s = fn(None, x, (-1,))
        finally:
            h.remove()
            cfg._attn_implementation = old
        ref = seen[0][:, :, 0, 1:].sum(1).float()[:, token_groups(engine)].mean(-1)
        gap = float((s - ref).abs().max() / ref.abs().max())
        gate(gap < 1e-3, "CLS attention of the port", f"relative gap to the model's own attention {gap:.2e} (need < 1e-3)")
        hit = tot = 0
        for it in items[:20]:
            x, _ = clean_pixels(kind, it)
            with torch.no_grad():
                vis = engine.project(x)[0]
            for q in it["questions"]:
                y, n = engine.finish(engine.prefix(engine.ids(q["text"]), vis), [np.arange(engine.s["n"])])[0]
                hit, tot = hit + int((y > n) == (q["label"] == "yes")), tot + 1
        res = dict(port_attention_gap=gap, pilot_full_accuracy=hit / tot)
        save_json(OUT / kind / "check.json", res)
        gate(hit / tot >= 0.75, "clean accuracy on 20 images", f"{hit / tot:.3f} (need >= 0.75)")


# ---------------------------------------------------------------- main evaluation
def gaussian(x, img, i):
    g = np.random.Generator(np.random.PCG64(det_seed(f"gauss:32:{img}:" + ("exp14" if i == 0 else f"exp15:s{i}"))))
    return (x + torch.from_numpy(g.normal(0, 32 / 255, tuple(x.shape)).astype(np.float32))).clamp(0, 1)


def views(kind, item):
    x, archived = clean_pixels(kind, item)
    adv = torch.from_numpy(np.load(OUT / kind / "adv" / f"{item['stem']}.npy"))
    out = {SPEC[kind]["attack"]: adv}
    if kind == "llava":
        out["cira_release"] = archived
    for i in range(sum(c.startswith("sigma32") for c in SPEC[kind]["conds"])):
        out[f"sigma32_s{i}"] = gaussian(x, item["image"], i)
    assert tuple(out) == SPEC[kind]["conds"]
    return x, out


def stage_eval(kind, engine, n_images=300):
    spec, path = SPEC[kind], OUT / kind / "eval.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS rows (condition TEXT, arm TEXT, image TEXT, question_id TEXT, label TEXT, logit_yes REAL,"
               " logit_no REAL, correct INTEGER, d INTEGER, PRIMARY KEY (condition, arm, image, question_id))")
    db.execute("CREATE TABLE IF NOT EXISTS done (image TEXT PRIMARY KEY, seconds REAL)")
    done, t0, made, k = {r[0] for r in db.execute("SELECT image FROM done")}, time.time(), 0, spec["k"]
    full_sel = np.arange(spec["n"])
    if kind == "llava" and len(done) >= 20:
        replay_gate(db)
    for i, it in enumerate(cohort()[:n_images]):
        img = it["image"]
        if img in done:
            continue
        t1, buf = time.time(), []
        x, vs = views(kind, it)
        with torch.no_grad():
            zc, za = engine.project(x)[0], {c: engine.project(v)[0] for c, v in vs.items()}

        def put(cond, arm, q, sc, d):
            ok = int((sc[0] > sc[1]) == (q["label"] == "yes"))
            buf.append((cond, arm, img, str(q["question_id"]), q["label"], float(sc[0]), float(sc[1]), ok, int(d)))
        for q in it["questions"]:
            ids, qid = engine.ids(q["text"]), str(q["question_id"])
            c0 = engine.prefix(ids, zc)
            sc = np.sort(c0["order"][:k])
            put("clean", "full", q, engine.finish(c0, [full_sel])[0], 0)
            put("clean", "CC", q, engine.finish(c0, [sc])[0], 0)
            for cond, z in za.items():
                a0 = engine.prefix(ids, z)
                sa = np.sort(a0["order"][:k])
                tag = "gauss_sigma32_cc" if cond.startswith("sigma32") else "cira"
                nulls, d = make_nulls(c0["order"], a0["order"][:k], k, spec["side"], tag, img, qid)
                put(cond, "full", q, engine.finish(a0, [full_sel])[0], d)
                arms = {"AA": sa, "CA": sc, **{f"{n}:AA": s for n, s in nulls.items()}}
                for n, r in zip(arms, engine.finish(a0, list(arms.values()))):
                    put(cond, n, q, r, d)
                if not cond.startswith("sigma32"):
                    arms = {"AC": sa, **{f"{n}:AC": s for n, s in nulls.items()}}
                    for n, r in zip(arms, engine.finish(c0, list(arms.values()))):
                        put(cond, n, q, r, d)
        db.executemany("INSERT OR REPLACE INTO rows VALUES (?,?,?,?,?,?,?,?,?)", buf)
        db.execute("INSERT OR REPLACE INTO done VALUES (?,?)", (img, time.time() - t1))
        db.commit()
        made += 1
        if made % 10 == 0 or i == n_images - 1:
            print(f"[eval:{kind}] {i + 1}/{n_images} | {(time.time() - t0) / made:.1f} s/img", flush=True)
        if kind == "llava" and i == 19:
            replay_gate(db)
    n = db.execute("SELECT COUNT(*) FROM rows").fetchone()[0]
    nq = sum(len(i["questions"]) for i in cohort()[:n_images])
    want = nq * (2 + sum(24 if not c.startswith("sigma32") else 13 for c in spec["conds"]))
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db.close()
    gate(n == want, "row count", f"{n} of {want}")
    save_json(OUT / kind / "eval_done.json", dict(rows=n, session_hours=(time.time() - t0) / 3600))


def replay_gate(db):
    """Full-model answers must equal the E2a run (same model, same images) on the first 20 images."""
    old = sqlite3.connect(f"file:{BASE / 'runs/e2a_llava15_divprune/e2a_results.sqlite'}?mode=ro", uri=True)
    names = {"clean": "cira_clean", "cira_release": "cira", **{f"sigma32_s{i}": f"sigma32_s{i}" for i in range(5)}}
    hit = tot = 0
    for img in [i["image"] for i in cohort()[:20]]:
        for new, prev in names.items():
            a = dict(db.execute("SELECT question_id, correct FROM rows WHERE condition=? AND arm='full' AND image=?", (new, img)))
            b = dict(old.execute("SELECT question_id, correct FROM eval_rows WHERE condition=? AND arm='full' AND image=?", (prev, img)))
            assert a.keys() == b.keys() and a
            hit, tot = hit + sum(a[q] == b[q] for q in a), tot + len(a)
    save_json(OUT / "llava/replay.json", dict(n=tot, match=hit / tot))
    gate(hit / tot >= 0.99, "full-model answers vs E2a", f"{hit}/{tot} (need >= 99%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(SPEC), required=True)
    ap.add_argument("--stage", choices=["check", "attack", "eval"], required=True)
    a = ap.parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    need_model = not (a.model == "llava" and a.stage == "attack")
    eng = Engine(a.model) if need_model else None
    {"check": stage_check, "attack": stage_attack, "eval": stage_eval}[a.stage](a.model, eng)
    print(f"[done] {a.model} {a.stage}", flush=True)
