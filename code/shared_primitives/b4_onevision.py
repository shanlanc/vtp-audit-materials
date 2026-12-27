"""B4: Second Architecture LLaVA-OneVision-7B (SigLIP-SO400M + Qwen2-7B + Native AnyRes) Evaluation."""
import argparse
from contextlib import closing
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from torchvision.transforms.functional import gaussian_blur
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

def qwen2_last_token_vis_attn(layer, hidden_in, rotary, last_idx, valid_mask, vis_pos):
    attn = layer.self_attn
    norm_h = layer.input_layernorm(hidden_in)
    bsz, seq_len, _ = norm_h.shape
    row_idx = torch.arange(bsz, device=norm_h.device)
    q_in = norm_h[row_idx, last_idx].unsqueeze(1)
    q = attn.q_proj(q_in).view(bsz, 1, -1, attn.head_dim).transpose(1, 2)
    k = attn.k_proj(norm_h).view(bsz, seq_len, -1, attn.head_dim).transpose(1, 2)
    cos, sin = rotary
    cos_q = cos[row_idx, last_idx].unsqueeze(1)
    sin_q = sin[row_idx, last_idx].unsqueeze(1)
    q_rot, _ = apply_rotary_pos_emb(q, q, cos_q, sin_q)
    _, k_rot = apply_rotary_pos_emb(k, k, cos, sin)
    k_rep = repeat_kv(k_rot, attn.num_key_value_groups)
    scores = torch.matmul(q_rot, k_rep.transpose(2, 3)) * attn.scaling
    j = torch.arange(seq_len, device=norm_h.device).unsqueeze(0)
    blocked = (j > last_idx.unsqueeze(1)) | (~valid_mask)
    scores = scores.masked_fill(blocked[:, None, None, :], torch.finfo(scores.dtype).min)
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
    return probs[:, :, 0, :].mean(dim=1).gather(1, vis_pos)


from common_12b import (
    NULLS, ROOT, Rows12B, answer_normalizer, checkpoint_12b, cohorts, config,
    deterministic_seed, llm_layer_flops, sample_dual_nulls, save, vqa_score,
)

MODEL_DIR_CANDIDATES = (
    Path("<HF_MODELS_ROOT>/llava-onevision-7b"),
    Path("<DATA_ROOT>/hf_models/llava-onevision-7b"),
)
GAUSS_SIGMAS = (4, 8, 16, 32)
VISION_MAP = {"orig": (0, 0), "sel-jp50": (1, 0), "feat-jp50": (0, 1), "both-jp50": (1, 1)}


def resolve_onevision_dir() -> Path:
    for p in MODEL_DIR_CANDIDATES:
        if (p / "model.safetensors.index.json").is_file() and (p / "tokenizer.json").is_file():
            return p
    raise FileNotFoundError(f"LLaVA-OneVision-7B weights not found in {MODEL_DIR_CANDIDATES}")


def ov_jpeg50(px_patches: torch.Tensor) -> torch.Tensor:
    """Apply JPEG50 per [3, 384, 384] patch in [0, 1] float32 tensor of shape [P, 3, 384, 384]."""
    arr = px_patches.mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous().cpu().numpy()
    out = []
    for p in arr:
        with BytesIO() as bio:
            Image.fromarray(p).save(bio, format="JPEG", quality=50)
            bio.seek(0)
            with Image.open(bio) as im:
                out.append(np.array(im.convert("RGB")))
    stacked = np.stack(out, axis=0)
    return torch.as_tensor(stacked, device=px_patches.device).permute(0, 3, 1, 2).float().div_(255.0)


def ov_blur(px_patches: torch.Tensor) -> torch.Tensor:
    return gaussian_blur(px_patches, [7, 7], [1.0, 1.0]).clamp_(0.0, 1.0)


def ov_gaussian(px_patches: torch.Tensor, img_name: str, sigma: int) -> torch.Tensor:
    rng = np.random.Generator(np.random.PCG64(deterministic_seed(f"gauss:{sigma}:{img_name}")))
    noise = rng.normal(0.0, sigma / 255.0, size=tuple(px_patches.shape)).astype(np.float32)
    return (px_patches + torch.from_numpy(noise).to(px_patches.device)).clamp_(0.0, 1.0)


def solve_ov_pdrop(n_vis: int, rho: float = 0.25, n_txt: int = 55):
    """Solve 28-layer Qwen2 PDrop schedule at cuts (2, 7, 14) matching FastV(K=2, keep=round(rho*n_vis))."""
    target_k = max(8, int(round(rho * n_vis)))
    d, f = 3584.0, 18944.0
    c0, c1, c2 = 2, 7, 14
    total_l = 28
    target_flops = c0 * llm_layer_flops(n_txt + n_vis, d, f) + (total_l - c0) * llm_layer_flops(n_txt + target_k, d, f)
    best = None
    for r in np.linspace(0.08, 0.98, 4501):
        k1 = max(8, min(n_vis, int(round(n_vis * r))))
        k2 = max(4, min(k1, int(round(n_vis * (r ** 2)))))
        k3 = max(2, min(k2, int(round(n_vis * (r ** 3)))))
        cand = (c0 * llm_layer_flops(n_txt + n_vis, d, f) +
                (c1 - c0) * llm_layer_flops(n_txt + k1, d, f) +
                (c2 - c1) * llm_layer_flops(n_txt + k2, d, f) +
                (total_l - c2) * llm_layer_flops(n_txt + k3, d, f))
        rel = abs(cand - target_flops) / target_flops
        if best is None or rel < best[0]:
            best = (rel, (k1, k2, k3), float(r))
    assert best[0] < 0.01, f"OneVision PDrop FLOPs gap {best[0]} >= 1%"
    return {"n_vis": n_vis, "fastv_k": target_k, "cuts": [c0, c1, c2], "schedule": list(best[1]), "rel_gap": best[0]}


@dataclass
class OVState:
    hidden: torch.Tensor
    position: torch.Tensor
    valid: torch.Tensor
    mask4d: torch.Tensor
    rotary: tuple
    last: torch.Tensor


class OneVisionEngine:
    @torch.inference_mode()
    def __init__(self, model_dir: Path, pope_sample_items: list):
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device("cuda:0")
        self.dtype = torch.float16
        self.model_dir = model_dir

        self.processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.image_processor = self.processor.image_processor
        self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_dir, local_files_only=True, torch_dtype=self.dtype,
            low_cpu_mem_usage=True, attn_implementation="sdpa"
        ).eval().requires_grad_(False).to(self.device)

        self.core = self.model.model
        self.text = self.core.language_model
        self.num_layers = len(self.text.layers)
        assert self.num_layers == 28
        self.image_token_id = self.model.config.image_token_index
        self.pad_id = self.tokenizer.pad_token_id
        self.eos_id = self.tokenizer.eos_token_id
        self.pdrop_cache = {}

        cand_yes = [self.tokenizer.encode(s, add_special_tokens=False)[0] for s in ("Yes", " Yes", "yes")]
        cand_no = [self.tokenizer.encode(s, add_special_tokens=False)[0] for s in ("No", " No", "no")]
        item0 = pope_sample_items[0]
        px0, sz0 = self.load_clean_patches(ROOT / item0["path"])
        z0 = self.encode_patches(px0, sz0)
        lay0 = self.build_pope_layout([q["text"] for q in item0["questions"]], z0.shape[0])
        st0 = self.unpruned(lay0, z0)
        for li in range(self.num_layers):
            self.apply_layer(li, st0)
        last_h = st0.hidden[torch.arange(len(st0.hidden), device=self.device), st0.last]
        logits0 = self.model.lm_head(self.text.norm(last_h)).float()
        top1_ids = logits0.argmax(dim=-1).tolist()
        top1_strs = [self.tokenizer.decode([tid]) for tid in top1_ids]

        yes_mass = [(cid, float(logits0[:, cid].mean().item()), self.tokenizer.decode([cid])) for cid in dict.fromkeys(cand_yes)]
        no_mass = [(cid, float(logits0[:, cid].mean().item()), self.tokenizer.decode([cid])) for cid in dict.fromkeys(cand_no)]
        best_yes = max(yes_mass, key=lambda x: x[1])
        best_no = max(no_mass, key=lambda x: x[1])
        self.yes_id, self.no_id = best_yes[0], best_no[0]
        self.token_audit = {
            "yes_id": self.yes_id, "yes_str": best_yes[2],
            "no_id": self.no_id, "no_str": best_no[2],
            "sample_top1_tokens": top1_strs,
            "yes_candidates": yes_mass, "no_candidates": no_mass,
        }
        print("OneVision-7B loaded cleanly! Token audit:", self.token_audit, flush=True)

    def format_pope_prompt(self, question_text: str) -> str:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"{question_text}\nAnswer the question using a single word, Yes or No."}]}]
        return self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def format_vqa_prompt(self, question_text: str) -> str:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"{question_text}\nAnswer the question using a single word or short phrase."}]}]
        return self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def load_clean_patches(self, img_path: Path):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            out = self.image_processor(images=rgb, do_normalize=False, return_tensors="pt")
        pv = out.pixel_values
        if pv.ndim == 5:
            pv = pv[0]
        sz = torch.tensor([[h, w]], dtype=torch.long, device=self.device)
        return pv.to(self.device, dtype=torch.float32).clamp_(0.0, 1.0), sz

    @torch.inference_mode()
    def encode_patches(self, px_patches_01: torch.Tensor, image_sizes: torch.Tensor) -> torch.Tensor:
        normed = ((px_patches_01.float() - 0.5) / 0.5).to(self.dtype).unsqueeze(0)
        img_out = self.core.get_image_features(normed, image_sizes, return_dict=True)
        z = img_out.pooler_output[0].to(self.device, dtype=self.dtype)
        assert z.ndim == 2 and z.shape[1] == 3584 and torch.isfinite(z).all().item()
        return z

    def make_state(self, hidden: torch.Tensor, pos: torch.Tensor, valid: torch.Tensor) -> OVState:
        bsz, size = valid.shape
        idx = torch.arange(size, device=self.device)
        blocked = (idx[None, :] > idx[:, None])[None, None] | (~valid[:, None, None, :])
        width = (size + 7) // 8 * 8
        mask4d = torch.zeros((bsz, 1, size, width), device=self.device, dtype=self.dtype)[..., :size]
        mask4d.masked_fill_(blocked, torch.finfo(self.dtype).min)
        rotary = self.text.rotary_emb(hidden, pos)
        last = valid.sum(dim=1) - 1
        return OVState(hidden, pos, valid, mask4d, rotary, last)

    def build_pope_layout(self, questions: list, n_vis: int):
        seqs = []
        vis_ranges = []
        for q in questions:
            raw = self.tokenizer.encode(self.format_pope_prompt(q), add_special_tokens=False)
            p_idx = raw.index(self.image_token_id)
            expanded = raw[:p_idx] + [self.image_token_id] * n_vis + raw[p_idx + 1:]
            seqs.append(expanded)
            vis_ranges.append((p_idx, p_idx + n_vis))
        bsz = len(seqs)
        max_l = max(len(s) for s in seqs)
        ids = torch.full((bsz, max_l), self.pad_id, dtype=torch.long, device=self.device)
        valid = torch.zeros((bsz, max_l), dtype=torch.bool, device=self.device)
        vis_pos = torch.zeros((bsz, n_vis), dtype=torch.long, device=self.device)
        for b, (s, (v0, v1)) in enumerate(zip(seqs, vis_ranges)):
            ids[b, :len(s)] = torch.tensor(s, dtype=torch.long, device=self.device)
            valid[b, :len(s)] = True
            vis_pos[b] = torch.arange(v0, v1, device=self.device)
        pos = torch.arange(max_l, device=self.device).unsqueeze(0).expand(bsz, -1).clone()
        return ids, valid, pos, vis_pos

    def unpruned(self, layout, z: torch.Tensor) -> OVState:
        ids, valid, pos, _ = layout
        hidden = self.text.embed_tokens(ids)
        vmask = (ids == self.image_token_id).unsqueeze(-1)
        z_exp = z.to(self.dtype).unsqueeze(0).expand(len(ids), -1, -1).contiguous()
        hidden = hidden.masked_scatter(vmask, z_exp)
        return self.make_state(hidden, pos, valid)

    def subset_vis(self, state: OVState, active_vis_pos: torch.Tensor, keep_local: torch.Tensor):
        bsz, seq_len, dim = state.hidden.shape
        keep_sorted = keep_local.sort(dim=1).values
        kept_vis = active_vis_pos.gather(1, keep_sorted)
        is_v = torch.zeros((bsz, seq_len), dtype=torch.bool, device=self.device)
        is_v.scatter_(1, active_vis_pos, True)
        keep_mask = ~is_v
        keep_mask.scatter_(1, kept_vis, True)
        next_len = int(keep_mask[0].sum().item())
        idx = torch.nonzero(keep_mask, as_tuple=False)[:, 1].view(bsz, next_len)
        h_new = state.hidden.gather(1, idx.unsqueeze(-1).expand(-1, -1, dim))
        p_new = state.position.gather(1, idx)
        v_new = state.valid.gather(1, idx)
        new_is_v = is_v.gather(1, idx)
        new_vpos = torch.nonzero(new_is_v, as_tuple=False)[:, 1].view(bsz, keep_sorted.shape[1])
        return self.make_state(h_new, p_new, v_new), new_vpos, keep_sorted

    def apply_layer(self, layer_idx: int, state: OVState, vis_pos: torch.Tensor = None):
        layer = self.text.layers[layer_idx]
        rank = None
        if vis_pos is not None:
            rank = qwen2_last_token_vis_attn(layer, state.hidden, state.rotary, state.last, state.valid, vis_pos)
        self.text.config._attn_implementation = "sdpa"
        out_h = layer(state.hidden, attention_mask=state.mask4d, position_ids=state.position,
                      position_embeddings=state.rotary, use_cache=False)
        state.hidden = out_h[0] if isinstance(out_h, tuple) else out_h
        return rank

    def ending_logits(self, state: OVState) -> np.ndarray:
        last_h = state.hidden[torch.arange(len(state.hidden), device=self.device), state.last]
        logits = self.model.lm_head(self.text.norm(last_h))
        return logits[:, [self.yes_id, self.no_id]].float().cpu().numpy()

    def full_scores(self, layout, z: torch.Tensor) -> np.ndarray:
        st = self.unpruned(layout, z)
        for li in range(self.num_layers):
            self.apply_layer(li, st)
        return self.ending_logits(st)

    def prefix_k2(self, layout, z: torch.Tensor):
        st = self.unpruned(layout, z)
        self.apply_layer(0, st)
        rank = self.apply_layer(1, st, layout[3])
        order = torch.argsort(rank, dim=-1, descending=True, stable=True).cpu().numpy()
        return st, rank, order

    def fastv_branches(self, prefix_state: OVState, vis_pos0: torch.Tensor, choices: dict) -> dict:
        out = {}
        items = list(choices.items())
        for start in range(0, len(items), 2):
            chunk = items[start:start + 2]
            states = {}
            for name, arr in chunk:
                st, _, _ = self.subset_vis(prefix_state, vis_pos0, torch.as_tensor(arr, dtype=torch.long, device=self.device))
                states[name] = st
            for li in range(2, self.num_layers):
                for st in states.values():
                    self.apply_layer(li, st)
            for name, st in states.items():
                out[name] = self.ending_logits(st)
            del states
        return out

    def get_pdrop_sched(self, n_vis: int):
        if n_vis not in self.pdrop_cache:
            self.pdrop_cache[n_vis] = solve_ov_pdrop(n_vis, rho=0.25)
        return self.pdrop_cache[n_vis]

    def pdrop_native(self, layout, z: torch.Tensor):
        n_vis = z.shape[0]
        sch = self.get_pdrop_sched(n_vis)
        cuts = sch["cuts"]
        ks = sch["schedule"]
        bsz = len(layout[0])
        st = self.unpruned(layout, z)
        vpos = layout[3].clone()
        orig_ids = torch.arange(n_vis, device=self.device).unsqueeze(0).expand(bsz, -1).clone()
        cut_map = {cuts[0] - 1: ks[0], cuts[1] - 1: ks[1], cuts[2] - 1: ks[2]}
        orders, sels = [], []
        for li in range(self.num_layers):
            if li in cut_map:
                rk = self.apply_layer(li, st, vpos)
                ord_loc = torch.argsort(rk, dim=-1, descending=True, stable=True)
                ord_orig = orig_ids.gather(1, ord_loc)
                k_nx = cut_map[li]
                st, vpos, k_sorted = self.subset_vis(st, vpos, ord_loc[:, :k_nx])
                orig_ids = orig_ids.gather(1, k_sorted)
                orders.append(ord_orig.cpu().numpy())
                sels.append(orig_ids.cpu().numpy())
            else:
                self.apply_layer(li, st)
        return self.ending_logits(st), orders, sels, sch

    def pdrop_replay(self, layout, z: torch.Tensor, named_tuples: dict, sch: dict):
        cuts = sch["cuts"]
        bsz = len(layout[0])
        base = self.unpruned(layout, z)
        for li in range(cuts[0]):
            self.apply_layer(li, base)
        out = {}
        items = list(named_tuples.items())
        for start in range(0, len(items), 2):
            chunk = items[start:start + 2]
            branches = {}
            for name, (s1, s2, s3) in chunk:
                s1_t = torch.as_tensor(s1, dtype=torch.long, device=self.device)
                st, vp, s1_s = self.subset_vis(base, layout[3], s1_t)
                branches[name] = [st, vp, s1_s, torch.as_tensor(s2, dtype=torch.long, device=self.device),
                                  torch.as_tensor(s3, dtype=torch.long, device=self.device)]
            for li in range(cuts[0], cuts[1]):
                for b in branches.values():
                    self.apply_layer(li, b[0])
            for b in branches.values():
                st, vp, cids, s2_t, _ = b
                mloc = (cids.unsqueeze(2) == s2_t.unsqueeze(1)).any(dim=2)
                kloc = torch.nonzero(mloc, as_tuple=False)[:, 1].view(bsz, s2_t.shape[1])
                st2, vp2, ks2 = self.subset_vis(st, vp, kloc)
                b[0], b[1], b[2] = st2, vp2, cids.gather(1, ks2)
            for li in range(cuts[1], cuts[2]):
                for b in branches.values():
                    self.apply_layer(li, b[0])
            for b in branches.values():
                st, vp, cids, _, s3_t = b
                mloc = (cids.unsqueeze(2) == s3_t.unsqueeze(1)).any(dim=2)
                kloc = torch.nonzero(mloc, as_tuple=False)[:, 1].view(bsz, s3_t.shape[1])
                st3, vp3, ks3 = self.subset_vis(st, vp, kloc)
                b[0], b[1], b[2] = st3, vp3, cids.gather(1, ks3)
            for li in range(cuts[2], self.num_layers):
                for b in branches.values():
                    self.apply_layer(li, b[0])
            for name, b in branches.items():
                out[name] = self.ending_logits(b[0])
            del branches
        return out

    @torch.inference_mode()
    def vqa_select_fastv(self, question_text: str, z: torch.Tensor, k_keep: int) -> np.ndarray:
        raw = self.tokenizer.encode(self.format_vqa_prompt(question_text), add_special_tokens=False)
        p_idx = raw.index(self.image_token_id)
        n_vis = z.shape[0]
        seq = raw[:p_idx] + [self.image_token_id] * n_vis + raw[p_idx + 1:]
        ids = torch.tensor([seq], dtype=torch.long, device=self.device)
        valid = torch.ones_like(ids, dtype=torch.bool)
        pos = torch.arange(len(seq), device=self.device).unsqueeze(0)
        vis_pos = torch.arange(p_idx, p_idx + n_vis, device=self.device).unsqueeze(0)
        _, _, order = self.prefix_k2((ids, valid, pos, vis_pos), z)
        return order[0, :k_keep]

    @torch.inference_mode()
    def greedy_generate(self, question_text: str, z: torch.Tensor, pruner: str = "full",
                        selected_vis=None, steps: int = 16, fixed: bool = False, timing: bool = False):
        raw = self.tokenizer.encode(self.format_vqa_prompt(question_text), add_special_tokens=False)
        p_idx = raw.index(self.image_token_id)
        n_vis = z.shape[0]
        k_keep = max(8, int(round(0.25 * n_vis)))
        seq = raw[:p_idx] + [self.image_token_id] * n_vis + raw[p_idx + 1:]
        ids = torch.tensor([seq], dtype=torch.long, device=self.device)
        valid = torch.ones_like(ids, dtype=torch.bool)
        pos = torch.arange(len(seq), device=self.device).unsqueeze(0)
        vpos = torch.arange(p_idx, p_idx + n_vis, device=self.device).unsqueeze(0)
        st = self.unpruned((ids, valid, pos, vpos), z)
        cache = DynamicCache()
        next_pos_base = len(seq)
        out_ids = []
        t_first = None

        pdrop_cuts = {}
        if pruner == "pdrop":
            sch = self.get_pdrop_sched(n_vis)
            pdrop_cuts = {sch["cuts"][0] - 1: sch["schedule"][0],
                          sch["cuts"][1] - 1: sch["schedule"][1],
                          sch["cuts"][2] - 1: sch["schedule"][2]}

        for step in range(steps):
            for li, layer in enumerate(self.text.layers):
                do_fastv = (step == 0 and pruner == "fastv" and li == 1)
                do_pdrop = (step == 0 and pruner == "pdrop" and li in pdrop_cuts)
                native_attn = (do_fastv and selected_vis is None) or do_pdrop
                vis_rank = qwen2_last_token_vis_attn(layer, st.hidden, st.rotary, st.last, st.valid, vpos) if native_attn else None
                self.text.config._attn_implementation = "sdpa"
                out_h = layer(st.hidden, attention_mask=st.mask4d if step == 0 else None,
                              position_ids=st.position, position_embeddings=st.rotary,
                              past_key_values=cache, use_cache=True)
                st.hidden = out_h[0] if isinstance(out_h, tuple) else out_h

                if do_fastv:
                    choice = (vis_rank.argsort(dim=1, descending=True, stable=True)[:, :k_keep]
                              if selected_vis is None else torch.as_tensor(selected_vis, dtype=torch.long, device=self.device).reshape(1, -1))
                    keep_s = choice.sort(dim=1).values
                    kept_v = vpos.gather(1, keep_s)
                    is_v = torch.zeros((1, st.hidden.shape[1]), dtype=torch.bool, device=self.device)
                    is_v.scatter_(1, vpos, True)
                    km = ~is_v
                    km.scatter_(1, kept_v, True)
                    idx_k = torch.nonzero(km, as_tuple=False)[:, 1].view(1, -1)
                    st = self.make_state(st.hidden.gather(1, idx_k.unsqueeze(-1).expand(-1, -1, st.hidden.shape[-1])),
                                         st.position.gather(1, idx_k), st.valid.gather(1, idx_k))
                    for pl in (0, 1):
                        ikv = idx_k[:, None, :, None].expand(-1, cache.layers[pl].keys.shape[1], -1, cache.layers[pl].keys.shape[3])
                        cache.layers[pl].keys = cache.layers[pl].keys.gather(2, ikv)
                        cache.layers[pl].values = cache.layers[pl].values.gather(2, ikv)
                elif do_pdrop:
                    k_nx = pdrop_cuts[li]
                    choice = vis_rank.argsort(dim=1, descending=True, stable=True)[:, :k_nx]
                    keep_s = choice.sort(dim=1).values
                    kept_v = vpos.gather(1, keep_s)
                    is_v = torch.zeros((1, st.hidden.shape[1]), dtype=torch.bool, device=self.device)
                    is_v.scatter_(1, vpos, True)
                    km = ~is_v
                    km.scatter_(1, kept_v, True)
                    idx_k = torch.nonzero(km, as_tuple=False)[:, 1].view(1, -1)
                    new_is_v = is_v.gather(1, idx_k)
                    vpos = torch.nonzero(new_is_v, as_tuple=False)[:, 1].view(1, k_nx)
                    st = self.make_state(st.hidden.gather(1, idx_k.unsqueeze(-1).expand(-1, -1, st.hidden.shape[-1])),
                                         st.position.gather(1, idx_k), st.valid.gather(1, idx_k))
                    for pl in range(li + 1):
                        ikv = idx_k[:, None, :, None].expand(-1, cache.layers[pl].keys.shape[1], -1, cache.layers[pl].keys.shape[3])
                        cache.layers[pl].keys = cache.layers[pl].keys.gather(2, ikv)
                        cache.layers[pl].values = cache.layers[pl].values.gather(2, ikv)

            logits = self.model.lm_head(self.text.norm(st.hidden[:, -1]))
            if fixed and self.eos_id is not None:
                logits[:, self.eos_id] = -float("inf")
            tok = logits.argmax(dim=-1)
            out_ids.append(int(tok.item()))
            if step == 0 and timing:
                torch.cuda.synchronize()
                t_first = time.perf_counter()
            if step == steps - 1 or (not fixed and out_ids[-1] == self.eos_id):
                break
            npos = torch.tensor([[next_pos_base + step]], dtype=torch.long, device=self.device)
            emb = self.text.embed_tokens(tok.unsqueeze(0))
            st = OVState(emb, npos, torch.ones_like(npos, dtype=torch.bool), None, self.text.rotary_emb(emb, npos), torch.zeros(1, dtype=torch.long, device=self.device))

        if timing:
            torch.cuda.synchronize()
        return self.tokenizer.decode(out_ids, skip_special_tokens=True).strip(), t_first


def put_ov_pope(rows: Rows12B, cond: str, method: str, arm: str, item: dict, logits: np.ndarray, meta_list=None):
    vals = logits[:, 0] - logits[:, 1]
    name = item["image"]
    for i, (q, val, raw) in enumerate(zip(item["questions"], vals, logits, strict=True)):
        qid = str(q["question_id"])
        sc = float(val)
        pred = "yes" if sc > 0 else "no"
        extra = {} if meta_list is None else (meta_list[i] if isinstance(meta_list, list) else meta_list)
        rows.put(cond, method, arm, f"{name}|{qid}", {
            "image_id": name, "question_id": qid, "label": q["label"],
            "logit_yes": float(raw[0]), "logit_no": float(raw[1]),
            "score": sc, "pred": pred, "correct": int(pred == q["label"]),
            **extra,
        })


def sample_ov_pdrop_nulls(c_orders_q, a_sel_q, sch, n_vis: int, seed_prefix: str, reps: int = 5):
    k1, k2, k3 = sch["schedule"]
    ord0 = c_orders_q[0]
    rank_pos = np.empty(n_vis, dtype=np.int64)
    rank_pos[ord0] = np.arange(n_vis)
    b_band = max(16, int(round(0.055 * n_vis)))

    s1_picks, _ = sample_dual_nulls(ord0, a_sel_q[0], k1, f"{seed_prefix}:s1", reps=reps, base_band=b_band)
    m2_t = int(np.isin(c_orders_q[1][:k2], a_sel_q[1]).sum())
    m3_t = int(np.isin(c_orders_q[2][:k3], a_sel_q[2]).sum())

    tuples = {}
    for (kind, r), s1 in s1_picks.items():
        s1_rk = s1[np.argsort(rank_pos[s1], kind="stable")]
        d2 = max(0, min(k2, len(s1_rk) - k2, k2 - m2_t))
        fake2 = np.concatenate((s1_rk[:k2 - d2], s1_rk[k2:k2 + d2]))
        s2 = sample_dual_nulls(s1_rk, fake2, k2, f"{seed_prefix}:s2:{kind}:{r}", reps=1, base_band=min(b_band, k2 // 2))[0][kind, 0]

        s2_rk = s2[np.argsort(rank_pos[s2], kind="stable")]
        d3 = max(0, min(k3, len(s2_rk) - k3, k3 - m3_t))
        fake3 = np.concatenate((s2_rk[:k3 - d3], s2_rk[k3:k3 + d3]))
        s3 = sample_dual_nulls(s2_rk, fake3, k3, f"{seed_prefix}:s3:{kind}:{r}", reps=1, base_band=min(b_band, max(1, k3 // 2)))[0][kind, 0]
        tuples[kind, r] = (np.sort(s1), np.sort(s2), np.sort(s3))

    meta = {"m_overlap": m3_t, "d_swapped": k3 - m3_t, "band_expanded": bool((k3 - m3_t) > min(b_band, max(1, k3 // 2))), "n_vis": n_vis}
    return tuples, meta


@torch.inference_mode()
def run_b4(run: Path, smoke_only: bool = False):
    model_dir = resolve_onevision_dir()
    _, pope, text_by_img = cohorts()
    normalizer = answer_normalizer(config(ROOT / "data/exp7_textvqa/normalization.json"))
    ov = OneVisionEngine(model_dir, pope[:5])

    smoke_recs = []
    for item in pope[:5]:
        px_c, sz = ov.load_clean_patches(ROOT / item["path"])
        px_g = ov_gaussian(px_c, item["image"], 16)
        zc = ov.encode_patches(px_c, sz)
        zg = ov.encode_patches(px_g, sz)
        assert zc.shape == zg.shape, f"AnyRes visual token count mismatch: {zc.shape} vs {zg.shape}"
        n_vis = zc.shape[0]
        k_keep = max(8, int(round(0.25 * n_vis)))
        qs = [q["text"] for q in item["questions"]]
        lay_c = ov.build_pope_layout(qs, n_vis)
        lay_g = ov.build_pope_layout(qs, zg.shape[0])
        assert torch.equal(lay_c[3], lay_g[3]), "vis_pos mismatch!"

        pref_c, _, ord_c = ov.prefix_k2(lay_c, zc)
        f_nat = ov.fastv_branches(pref_c, lay_c[3], {"nat": ord_c[:, :k_keep]})["nat"]
        f_rep = ov.fastv_branches(pref_c, lay_c[3], {"CC": ord_c[:, :k_keep].copy()})["CC"]
        f_diff = float(np.max(np.abs((f_nat[:, 0] - f_nat[:, 1]) - (f_rep[:, 0] - f_rep[:, 1]))))

        pd_nat, _, pd_sel, sch = ov.pdrop_native(lay_c, zc)
        pd_rep = ov.pdrop_replay(lay_c, zc, {"CC": tuple(pd_sel)}, sch)["CC"]
        pd_diff = float(np.max(np.abs((pd_nat[:, 0] - pd_nat[:, 1]) - (pd_rep[:, 0] - pd_rep[:, 1]))))
        pd_flips = int(np.count_nonzero(((pd_nat[:, 0] - pd_nat[:, 1]) > 0) != ((pd_rep[:, 0] - pd_rep[:, 1]) > 0)))
        if f_diff >= 1e-4 or pd_diff >= 1e-4 or pd_flips > 0:
            raise ValueError(f"OneVision smoke failed: f_diff={f_diff}, pd_diff={pd_diff}, flips={pd_flips}")
        smoke_recs.append({"image": item["image"], "n_vis": n_vis, "fastv_k": k_keep, "pdrop_sched": sch["schedule"],
                           "fastv_diff": f_diff, "pdrop_diff": pd_diff})

    save(run / "b4_smoke.json", {"passed": True, "model_dir": str(model_dir), "token_audit": ov.token_audit, "records": smoke_recs})
    print("B4 OneVision-7B smoke PASSED! Sample n_vis:", [r["n_vis"] for r in smoke_recs], flush=True)
    if smoke_only:
        return

    with closing(checkpoint_12b(run)) as conn:
        t0 = time.time()
        rows_p = Rows12B(conn, "B4_pope", "pope")
        for idx, item in enumerate(pope, 1):
            img = item["image"]
            if rows_p.done(img):
                continue
            px_c, sz = ov.load_clean_patches(ROOT / item["path"])
            zc = ov.encode_patches(px_c, sz)
            n_vis = zc.shape[0]
            k_keep = max(8, int(round(0.25 * n_vis)))
            b_band = max(16, int(round(0.055 * n_vis)))
            qs = [q["text"] for q in item["questions"]]
            qids = [str(q["question_id"]) for q in item["questions"]]
            lay = ov.build_pope_layout(qs, n_vis)

            full_c = ov.full_scores(lay, zc)
            pref_c, rank_c, ord_c = ov.prefix_k2(lay, zc)
            fastv_c = ov.fastv_branches(pref_c, lay[3], {"CC": ord_c[:, :k_keep]})["CC"]
            pdrop_c, pd_ord_c, pd_sel_c, sch = ov.pdrop_native(lay, zc)

            z_blur = ov.encode_patches(ov_blur(px_c), sz)
            _, _, ord_blur = ov.prefix_k2(lay, z_blur)
            r_norm = (rank_c.float() / rank_c.float().sum(dim=1, keepdim=True)).cpu().numpy()
            r_sorted = np.take_along_axis(r_norm, ord_c, axis=1)
            sc_full = full_c[:, 0] - full_c[:, 1]
            sc_fastv = fastv_c[:, 0] - fastv_c[:, 1]
            covs = []
            for qi in range(len(qs)):
                m_ov = int(np.isin(ord_c[qi, :k_keep], ord_blur[qi, :k_keep]).sum())
                covs.append({
                    "n_vis": n_vis, "k_keep": k_keep,
                    "m_full_clean": float(abs(sc_full[qi])),
                    "dm_prune_clean": float(abs(sc_full[qi]) - abs(sc_fastv[qi])),
                    "j_view_clean": float(m_ov / (2 * k_keep - m_ov)),
                    "band_gap_clean": float(r_sorted[qi, k_keep - b_band:k_keep].mean() - r_sorted[qi, k_keep:k_keep + b_band].mean()),
                })

            put_ov_pope(rows_p, "clean", "full", "orig", item, full_c, [{"n_vis": n_vis}] * len(qs))
            put_ov_pope(rows_p, "clean", "fastv", "orig", item, fastv_c, covs)
            put_ov_pope(rows_p, "clean", "pdrop", "orig", item, pdrop_c, [{"n_vis": n_vis}] * len(qs))

            for sigma in GAUSS_SIGMAS:
                cond = f"gauss_sigma{sigma}"
                za = ov.encode_patches(ov_gaussian(px_c, img, sigma), sz)
                assert za.shape == zc.shape
                full_a = ov.full_scores(lay, za)
                put_ov_pope(rows_p, cond, "full", "orig", item, full_a)

                pref_a, _, ord_a = ov.prefix_k2(lay, za)
                cf, af = ord_c[:, :k_keep], ord_a[:, :k_keep]
                fc_map = {"AC": af}
                fa_map = {"AA": af, "CA": cf}
                f_meta = []
                nstacks = {}
                for qi, qid in enumerate(qids):
                    picks, mf = sample_dual_nulls(ord_c[qi], af[qi], k_keep, f"b4:fastv:{img}:{qid}:{cond}", reps=5, base_band=b_band)
                    mf["n_vis"] = n_vis
                    f_meta.append(mf)
                    for nk, sel in picks.items():
                        nstacks.setdefault(nk, []).append(sel)
                for (kind, rep), arr in nstacks.items():
                    st_arr = np.stack(arr)
                    fc_map[f"N_{kind}_{rep}"] = st_arr
                    fa_map[f"N_{kind}_{rep}"] = st_arr
                res_fc = ov.fastv_branches(pref_c, lay[3], fc_map)
                res_fa = ov.fastv_branches(pref_a, lay[3], fa_map)
                put_ov_pope(rows_p, cond, "fastv", "CC", item, fastv_c, f_meta)
                put_ov_pope(rows_p, cond, "fastv", "AA", item, res_fa["AA"], f_meta)
                put_ov_pope(rows_p, cond, "fastv", "CA", item, res_fa["CA"], f_meta)
                put_ov_pope(rows_p, cond, "fastv", "AC", item, res_fc["AC"], f_meta)
                for kind in NULLS:
                    for rep in range(5):
                        put_ov_pope(rows_p, cond, "fastv", f"{kind}:{rep}:AC", item, res_fc[f"N_{kind}_{rep}"], f_meta)
                        put_ov_pope(rows_p, cond, "fastv", f"{kind}:{rep}:AA", item, res_fa[f"N_{kind}_{rep}"], f_meta)

                pdrop_a, _, pd_sel_a, _ = ov.pdrop_native(lay, za)
                pdc_map = {"AC": tuple(pd_sel_a)}
                pda_map = {"CA": tuple(pd_sel_c)}
                pd_meta = []
                by_nr = {}
                for qi, qid in enumerate(qids):
                    ntups, mp = sample_ov_pdrop_nulls([pd_ord_c[s][qi] for s in range(3)], [pd_sel_a[s][qi] for s in range(3)],
                                                      sch, n_vis, f"b4:pdrop:{img}:{qid}:{cond}", reps=5)
                    pd_meta.append(mp)
                    for nr_key, tup in ntups.items():
                        by_nr.setdefault(nr_key, [[], [], []])
                        for s in range(3):
                            by_nr[nr_key][s].append(tup[s])
                for (kind, rep), slist in by_nr.items():
                    tb = tuple(np.stack(slist[s]) for s in range(3))
                    pdc_map[f"N_{kind}_{rep}"] = tb
                    pda_map[f"N_{kind}_{rep}"] = tb
                res_pdc = ov.pdrop_replay(lay, zc, pdc_map, sch)
                res_pda = ov.pdrop_replay(lay, za, pda_map, sch)
                put_ov_pope(rows_p, cond, "pdrop", "CC", item, pdrop_c, pd_meta)
                put_ov_pope(rows_p, cond, "pdrop", "AA", item, pdrop_a, pd_meta)
                put_ov_pope(rows_p, cond, "pdrop", "AC", item, res_pdc["AC"], pd_meta)
                put_ov_pope(rows_p, cond, "pdrop", "CA", item, res_pda["CA"], pd_meta)
                for kind in NULLS:
                    for rep in range(5):
                        put_ov_pope(rows_p, cond, "pdrop", f"{kind}:{rep}:AC", item, res_pdc[f"N_{kind}_{rep}"], pd_meta)
                        put_ov_pope(rows_p, cond, "pdrop", f"{kind}:{rep}:AA", item, res_pda[f"N_{kind}_{rep}"], pd_meta)

            rows_p.mark(img)
            if idx % 20 == 0 or idx == len(pope):
                conn.commit()
                print(f"[B4-POPE] Committed {idx}/{len(pope)} images ({time.time()-t0:.1f}s)", flush=True)

        t1 = time.time()
        rows_v = Rows12B(conn, "B4_textvqa", "textvqa")
        vqa_items = list(text_by_img.items())
        for idx, (img_name, q_rows) in enumerate(vqa_items, 1):
            if rows_v.done(img_name):
                continue
            px_0, sz = ov.load_clean_patches(ROOT / q_rows[0]["path"])
            px_1 = ov_jpeg50(px_0)
            z0 = ov.encode_patches(px_0, sz)
            z1 = ov.encode_patches(px_1, sz)
            n_vis = z0.shape[0]
            k_keep = max(8, int(round(0.25 * n_vis)))
            zs = (z0, z1)

            for qr in q_rows:
                qid = str(qr["question_id"])
                qtxt = qr["question"]
                for arm_f, z_use in (("orig", z0), ("both-jp50", z1)):
                    ans, _ = ov.greedy_generate(qtxt, z_use, pruner="full", steps=16)
                    sc = float(vqa_score(ans, qr["answers"], normalizer))
                    rows_v.put("clean", "full", arm_f, f"{img_name}|{qid}", {
                        "image_id": img_name, "question_id": qid, "answer": ans, "soft_score": sc, "correct": sc, "n_vis": n_vis
                    })
                sels = (ov.vqa_select_fastv(qtxt, z0, k_keep), ov.vqa_select_fastv(qtxt, z1, k_keep))
                for arm, (s_i, f_i) in VISION_MAP.items():
                    ans, _ = ov.greedy_generate(qtxt, zs[f_i], pruner="fastv", selected_vis=sels[s_i], steps=16)
                    sc = float(vqa_score(ans, qr["answers"], normalizer))
                    rows_v.put("clean", "fastv", arm, f"{img_name}|{qid}", {
                        "image_id": img_name, "question_id": qid, "answer": ans, "soft_score": sc, "correct": sc, "n_vis": n_vis
                    })
            rows_v.mark(img_name)
            if idx % 20 == 0 or idx == len(vqa_items):
                conn.commit()
                print(f"[B4-TextVQA] Committed {idx}/{len(vqa_items)} images ({time.time()-t1:.1f}s)", flush=True)

        lat_arms = (("full", "orig"), ("fastv", "orig"), ("pdrop", "orig"), ("fastv", "sel-jp50"))
        lat_roster = vqa_items[:30]

        def measure_ov_one(q_row, pruner_name, arm_name):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(ov.device)
            torch.cuda.synchronize()
            ts = time.perf_counter()
            px0, sz = ov.load_clean_patches(ROOT / q_row["path"])
            z0 = ov.encode_patches(px0, sz)
            n_vis = z0.shape[0]
            k_keep = max(8, int(round(0.25 * n_vis)))
            sel_ext = None
            if arm_name == "sel-jp50":
                z1 = ov.encode_patches(ov_jpeg50(px0), sz)
                sel_ext = ov.vqa_select_fastv(q_row["question"], z1, k_keep)
            _, tf = ov.greedy_generate(q_row["question"], z0, pruner=pruner_name, selected_vis=sel_ext, steps=32, fixed=True, timing=True)
            te = time.perf_counter()
            return {
                "n_vis": n_vis, "ttft_ms": (tf - ts) * 1000.0, "decode_ms": (te - tf) * 1000.0,
                "total_ms": (te - ts) * 1000.0, "peak_gib": float(torch.cuda.max_memory_allocated(ov.device) / (1024 ** 3)),
            }

        for w in range(5):
            measure_ov_one(lat_roster[w][1][0], "fastv", "orig")
        print("[B4-Latency] Warmup 5/5 complete", flush=True)

        rows_l = Rows12B(conn, "B4_latency", "textvqa")
        for idx, (img_name, q_rows) in enumerate(lat_roster, 1):
            if rows_l.done(img_name):
                continue
            for rep in (1, 2, 3):
                perm = np.random.default_rng(np.random.SeedSequence((42, rep, idx))).permutation(len(lat_arms))
                for pi in perm:
                    p_name, a_name = lat_arms[pi]
                    m_out = measure_ov_one(q_rows[0], p_name, a_name)
                    rows_l.put("clean", p_name, a_name, f"{img_name}|{rep}", {"image_id": img_name, "repeat": rep, **m_out})
            rows_l.mark(img_name)
            if idx % 10 == 0 or idx == len(lat_roster):
                conn.commit()
                print(f"[B4-Latency] Committed {idx}/{len(lat_roster)} images", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_b4(args.run, args.smoke)
