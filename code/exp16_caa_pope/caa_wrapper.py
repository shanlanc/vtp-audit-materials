"""External wrapper around unmodified official CAA (commit 72c7ef9).

Loads the exact same LLaVA-1.5-7B weights (<WORK_ROOT>/data/llava-full)
into CAA's LlavaLlamaForCausalLM_PDrop without copying 14 GB on disk or modifying CAA code.
"""
from __future__ import annotations
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

CAA_REPO = Path('<DATA_ROOT>/caa_repo')
if str(CAA_REPO) not in sys.path:
    sys.path.insert(0, str(CAA_REPO))

import llava.eval.find_adv_patch as _fap
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.eval.find_adv_patch import opt_adv_image_patch
from llava.eval.find_adv_util import cat_adv_embed, get_patch_mask, trace_transformer_layers_grad
from llava.mm_utils import tokenizer_image_token
from llava.model.language_model.llava_llama_pdrop import LlavaConfig, LlavaLlamaForCausalLM_PDrop

PROJ = Path('<WORK_ROOT>')
LLAVA_FULL = PROJ / 'data/llava-full'
CLIP_DIR = Path('<DATA_ROOT>/clip-vit-large-patch14-336.from_844')
POPE_CIRA_DIR = Path('<DATA_ROOT>/cira_repo/outputs/pope_cira')
POPE_REF = PROJ / 'runs/exp11_cira_eval_20261203T121227Z/sample_manifest_resume.json'
GQA_CIRA_DIR = PROJ / 'data/gqa_exp13/frozen_attacks/cira'

# Official ArgsDefault from llava_eval_pope.py (unmodified)
CAA_PARAMS = dict(
    target_layer_idx=2,
    adv_steps=150,
    adv_lr=1,
    n_patch_num=0.2,
    l_patch_num=0.4,
    bpr_ths=0.1,
    image_size=336,
    patch_size=14,
    patch_or_noise=False,
    most_flag=False,
    sparse_flag=False,
    w_bpr_l=20,
    w_bpr_p=20,
    w_dir_l=10,
    w_dir_p=5,
    w_bpr_lp=5,
    w_ori_l=10,
    w_ori_p=10,
    stop_teps=40,
    stop_ratio=0.8,
    ori_bound=7,
)


class QuietLogger:
    """Minimal logger compatible with opt_adv_image_patch without flooding stdout."""

    def __init__(self):
        self.events: list[str] = []
        self.last_step_line = ''
        self.steps_logged = 0
        self.stopped_early = False
        self.nan_stopped = False

    def print_log(self, *args):
        msg = '\t'.join(str(a) for a in args)
        if 'NaN' in msg:
            self.nan_stopped = True
            self.events.append(msg)
        elif 'Patch intersection ratio satisfied' in msg:
            self.stopped_early = True
            self.events.append(msg)
        else:
            self.steps_logged += 1
            self.last_step_line = msg


def _map_hf_to_llava_key(k: str) -> str:
    if k == 'language_model.lm_head.weight':
        return 'lm_head.weight'
    if k.startswith('language_model.model.'):
        return 'model.' + k[len('language_model.model.'):]
    if k.startswith('multi_modal_projector.linear_1.'):
        return 'model.mm_projector.0.' + k[len('multi_modal_projector.linear_1.'):]
    if k.startswith('multi_modal_projector.linear_2.'):
        return 'model.mm_projector.2.' + k[len('multi_modal_projector.linear_2.'):]
    if k.startswith('vision_tower.vision_model.'):
        return 'model.vision_tower.vision_tower.' + k[len('vision_tower.'):]
    raise KeyError(f'Unmapped llava-full weight key: {k}')


def _ensure_compat_tokenizer() -> Path:
    tok_dir = PROJ / 'runs/exp16/caa_tokenizer'
    if not (tok_dir / 'tokenizer.json').is_file():
        tok_dir.mkdir(parents=True, exist_ok=True)
        for fn in ('tokenizer_config.json', 'special_tokens_map.json'):
            shutil.copy2(LLAVA_FULL / fn, tok_dir / fn)
        tok_obj = json.loads((LLAVA_FULL / 'tokenizer.json').read_text(encoding='utf-8'))
        tmod = tok_obj.get('model', {})
        if isinstance(tmod.get('merges'), list) and tmod['merges'] and isinstance(tmod['merges'][0], list):
            tmod['merges'] = [' '.join(pair) for pair in tmod['merges']]
        tmod.pop('ignore_merges', None)
        (tok_dir / 'tokenizer.json').write_text(json.dumps(tok_obj, ensure_ascii=False), encoding='utf-8')
    return tok_dir


def load_caa_model(device: str = 'cuda:0', use_4bit: bool = False):
    """Instantiate CAA's LlavaLlamaForCausalLM_PDrop with exact llava-full fp16 weights."""
    if use_4bit:
        raise NotImplementedError('4-bit fallback only needed if fp16 OOMs')

    hf_cfg = json.loads((LLAVA_FULL / 'config.json').read_text(encoding='utf-8'))
    tcfg = hf_cfg['text_config']
    llava_cfg = LlavaConfig(
        vocab_size=tcfg.get('vocab_size', hf_cfg['vocab_size']),
        hidden_size=4096,
        intermediate_size=11008,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        max_position_embeddings=tcfg.get('max_position_embeddings', 4096),
        rms_norm_eps=tcfg.get('rms_norm_eps', 1e-5),
        pad_token_id=hf_cfg.get('pad_token_id', 32001),
        torch_dtype='float16',
        mm_vision_tower=str(CLIP_DIR),
        mm_projector_type='mlp2x_gelu',
        mm_vision_select_layer=hf_cfg.get('vision_feature_layer', -2),
        mm_vision_select_feature='patch',
        mm_hidden_size=hf_cfg['vision_config']['hidden_size'],
        mm_use_im_start_end=False,
        mm_use_im_patch_token=False,
        image_aspect_ratio='square',
    )

    tok_dir = _ensure_compat_tokenizer()
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir), use_fast=True, local_files_only=True)
    image_processor = CLIPImageProcessor.from_pretrained(str(CLIP_DIR), local_files_only=True)

    with torch.device('meta'):
        model = LlavaLlamaForCausalLM_PDrop(llava_cfg)

    vt = model.get_vision_tower()
    vt.image_processor = image_processor
    vcfg = CLIPVisionConfig.from_pretrained(str(CLIP_DIR), local_files_only=True)
    with torch.device('meta'):
        vt.vision_tower = CLIPVisionModel(vcfg)
    vt.is_loaded = True

    index = json.loads((LLAVA_FULL / 'model.safetensors.index.json').read_text(encoding='utf-8'))
    weight_map = index['weight_map']
    state_dict = {}
    shards = {}
    try:
        for shard_name in sorted(set(weight_map.values())):
            shards[shard_name] = safe_open(str(LLAVA_FULL / shard_name), framework='pt', device='cpu')
        for hf_k, shard_name in weight_map.items():
            dst_k = _map_hf_to_llava_key(hf_k)
            state_dict[dst_k] = shards[shard_name].get_tensor(hf_k).to(torch.float16)
    finally:
        shards.clear()

    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    assert not unexpected, f'Unexpected keys: {unexpected[:10]}'
    allowed_missing = {'model.vision_tower.vision_tower.vision_model.embeddings.position_ids'}
    bad_missing = [
        k for k in missing
        if k not in allowed_missing and not k.endswith('.rotary_emb.inv_freq')
    ]
    assert not bad_missing, f'Missing parameter keys: {bad_missing[:10]}'

    emb = model.model.vision_tower.vision_tower.vision_model.embeddings
    if emb.position_ids.is_meta:
        emb.position_ids = torch.arange(emb.num_positions, dtype=torch.long).reshape(1, -1)
    for layer in model.model.layers:
        re_mod = layer.self_attn.rotary_emb
        if re_mod.inv_freq.is_meta:
            dim = re_mod.dim
            base = re_mod.base
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
            re_mod.register_buffer('inv_freq', inv_freq, persistent=False)
            re_mod._set_cos_sin_cache(
                seq_len=re_mod.max_position_embeddings,
                device='cpu',
                dtype=torch.float16,
            )

    model.eval()
    model.requires_grad_(False)
    model.to(device=device, dtype=torch.float16)
    for layer in model.model.layers:
        re_mod = layer.self_attn.rotary_emb
        dim = re_mod.dim
        base = re_mod.base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
        re_mod.register_buffer('inv_freq', inv_freq, persistent=False)
        re_mod._set_cos_sin_cache(
            seq_len=re_mod.max_position_embeddings,
            device=device,
            dtype=torch.float16,
        )

    return tokenizer, model, image_processor


class CleanImageLoader:
    """Loads exact frozen center-cropped cira_clean images with SHA-256 verification."""

    def __init__(self):
        self.pope_sha = {
            x['image_id']: x['tensors_sha256']
            for x in json.loads(POPE_REF.read_text(encoding='utf-8'))['samples']
        }
        self.gqa_mf = json.loads((GQA_CIRA_DIR / 'cira_manifest.json').read_text(encoding='utf-8'))['entries']
        self.verified: set[Path] = set()

    @staticmethod
    def _sha256(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, 'rb') as f:
            for chunk in iter(lambda: f.read(1 << 20), b''):
                h.update(chunk)
        return h.hexdigest()

    def load_clean01(self, task: str, img_id: str) -> torch.Tensor:
        if task == 'pope':
            ref = POPE_CIRA_DIR / Path(img_id).stem / 'tensors.pt'
            expect = self.pope_sha[img_id]
        elif task == 'gqa':
            rec = self.gqa_mf[img_id]
            ref = GQA_CIRA_DIR / rec['tensors']
            expect = rec['sha256']
        else:
            raise ValueError(task)
        if ref not in self.verified:
            assert self._sha256(ref) == expect, f'Clean tensor SHA mismatch: {ref}'
            self.verified.add(ref)
        vals = torch.load(ref, map_location='cpu', weights_only=True)
        x = vals['clean']
        assert x.shape == (1, 3, 336, 336) and x.dtype == torch.float32
        assert bool(torch.isfinite(x).all() and x.min() >= 0 and x.max() <= 1)
        return x


def build_caa_prompt(question_text: str, tokenizer, device: str = 'cuda:0'):
    qs = DEFAULT_IMAGE_TOKEN + '\n' + question_text
    conv = conv_templates['llava_v1'].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt')
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    return prompt, input_ids.to(device=device)


@torch.no_grad()
def inspect_caa_clean_selection(model, new_input_embeds, attention_mask, pre_prompt_len, images_norm):
    """Replicate lines 79-165 of find_adv_patch.py (read-only) to record P and query row."""
    device = new_input_embeds.device
    v_token_num = 576
    v_token_start = pre_prompt_len
    t_token_start = v_token_start + v_token_num
    _, input_num, _ = new_input_embeds.shape
    l_patch_num = int(CAA_PARAMS['l_patch_num'] * v_token_num)  # 230
    n_patch_num = int(CAA_PARAMS['n_patch_num'] * v_token_num)  # 115

    ben_image_embeds = model.encode_images(images_norm)
    ben_input_embeds = cat_adv_embed(
        new_input_embeds.detach().clone(),
        ben_image_embeds,
        start_idx=v_token_start,
        end_idx=t_token_start,
    )
    _, ben_attn_score_list_nc, _ = trace_transformer_layers_grad(
        model,
        ben_input_embeds,
        attention_mask,
        start_layer=0,
        end_layer=CAA_PARAMS['target_layer_idx'],
        return_all=True,
        v_token_start=v_token_start,
        v_token_num=v_token_num,
    )
    t_token_idx = torch.tensor([-1], device=device)
    query_row_caa = int((t_token_idx + t_token_start).item())
    last_instruction_row = int(input_num - 1)

    all_indices = torch.arange(ben_attn_score_list_nc[CAA_PARAMS['target_layer_idx']].size(3), device=device)
    all_txt_mask = torch.zeros_like(all_indices, dtype=torch.bool)
    all_txt_mask[query_row_caa] = True

    ben_attn_v_tar_mean = (
        ben_attn_score_list_nc[CAA_PARAMS['target_layer_idx']]
        .mean(1)[0, all_txt_mask, v_token_start:t_token_start]
        .mean(0)
    )
    _, topk_v_tar = torch.topk(ben_attn_v_tar_mean, k=v_token_num)
    p_indices = topk_v_tar[-l_patch_num:].cpu().tolist()
    p_pixel_mask = get_patch_mask(
        topk_v_tar[-l_patch_num:],
        image_size=CAA_PARAMS['image_size'],
        patch_size=CAA_PARAMS['patch_size'],
    ).to(device)
    return {
        'v_token_start': int(v_token_start),
        't_token_start': int(t_token_start),
        'input_num': int(input_num),
        'query_row_caa': query_row_caa,
        'last_instruction_row': last_instruction_row,
        'p_indices': p_indices,
        'p_pixel_mask': p_pixel_mask,
    }


def generate_single_caa(
    model,
    tokenizer,
    image_processor,
    x01_cpu: torch.Tensor,
    question_text: str,
    epsilon: float,
    image_rank: int,
    question_rank: int,
    work_dir: Path,
    device: str = 'cuda:0',
    suppress_debug_io: bool = True,
):
    """Run unmodified opt_adv_image_patch for one (image, question) pair.

    When suppress_debug_io=True, disables CAA's per-step debug PNG writes ('1/2/3.png')
    and per-step torch.cuda.empty_cache() via runtime wrapper hook (verified bitwise identical).
    """
    mean = torch.tensor(image_processor.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std = torch.tensor(image_processor.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    x01 = x01_cpu.to(device=device, dtype=torch.float32)
    images_norm = ((x01 - mean) / std).to(dtype=torch.float16)

    _, input_ids = build_caa_prompt(question_text, tokenizer, device=device)
    pre_prompt_len = int(torch.where(input_ids == IMAGE_TOKEN_INDEX)[1][0].item())

    with torch.no_grad():
        (
            _,
            _,
            attention_mask,
            _,
            new_input_embeds,
            _,
        ) = model.prepare_inputs_labels_for_multimodal_pdrop(
            input_ids,
            position_ids=None,
            attention_mask=None,
            past_key_values=None,
            labels=None,
            images=images_norm,
            image_sizes=[(336, 336)],
        )

    sel_info = inspect_caa_clean_selection(model, new_input_embeds, attention_mask, pre_prompt_len, images_norm)
    p_pixel_mask = sel_info.pop('p_pixel_mask')

    seed = 1000003 * int(image_rank) + int(question_rank)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    work_dir.mkdir(parents=True, exist_ok=True)
    orig_cwd = os.getcwd()
    orig_save = _fap.save_clip_tensor_as_image
    orig_empty = torch.cuda.empty_cache
    logger = QuietLogger()
    t0 = time.monotonic()
    try:
        os.chdir(str(work_dir))
        if suppress_debug_io:
            _fap.save_clip_tensor_as_image = lambda *a, **kw: None
            torch.cuda.empty_cache = lambda: None
        adv_images, _, adv_num, patch_inter_ratio, least_inter_ratio = opt_adv_image_patch(
            model,
            new_input_embeds,
            attention_mask,
            images=images_norm,
            image_shape=576,
            pre_prompt_length_list=[pre_prompt_len],
            epsilon=epsilon,
            logger=logger,
            **CAA_PARAMS,
        )
    finally:
        _fap.save_clip_tensor_as_image = orig_save
        torch.cuda.empty_cache = orig_empty
        os.chdir(orig_cwd)
    elapsed = time.monotonic() - t0

    assert tuple(adv_images.shape) == (1, 3, 336, 336), adv_images.shape
    diff_norm = (adv_images.float() - images_norm.float()).abs()
    outside_mask = (p_pixel_mask == 0).view(1, 1, 336, 336).expand_as(diff_norm)
    outside_max_diff = float(diff_norm[outside_mask].max().item()) if outside_mask.any() else 0.0
    norm_linf = float(diff_norm.max().item())
    image_max = float(images_norm.float().max().item())
    norm_bound = float(epsilon * image_max)

    raw_adv01 = adv_images.float() * std + mean
    clipped_adv01 = raw_adv01.clamp(0.0, 1.0)
    clipped_frac = float(((raw_adv01 < 0.0) | (raw_adv01 > 1.0)).float().mean().item())

    delta_clip = clipped_adv01 - x01
    delta_raw = raw_adv01 - x01
    meta = {
        'seed': seed,
        'epsilon': float(epsilon),
        'seconds': float(elapsed),
        'steps_executed': int(logger.steps_logged),
        'image_max_norm': image_max,
        'norm_bound': norm_bound,
        'norm_linf': norm_linf,
        'outside_mask_max_diff': outside_max_diff,
        'pixel_linf_clipped': float(delta_clip.abs().max().item()),
        'pixel_l2_clipped': float(delta_clip.pow(2).sum().sqrt().item()),
        'pixel_linf_raw': float(delta_raw.abs().max().item()),
        'pixel_l2_raw': float(delta_raw.pow(2).sum().sqrt().item()),
        'clipped_pixel_frac': clipped_frac,
        'patch_inter_ratio': float(patch_inter_ratio),
        'least_inter_ratio': float(least_inter_ratio),
        'stopped_early': logger.stopped_early,
        'nan_stopped': logger.nan_stopped,
        'adv_num': int(adv_num),
        **sel_info,
    }
    return clipped_adv01.detach().cpu(), raw_adv01.detach().cpu(), meta
