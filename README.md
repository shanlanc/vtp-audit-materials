# Disentangling Selection Bias and Adversarial Steering in Visual Token Pruning

Code, figure generation scripts, summary metrics, dataset item-ID lists, preregistration specifications, and the accompanying technical report for:

> **Which Tokens or How Many? Disentangling Selection Bias and Adversarial Steering in Visual Token Pruning**  
> Hongxuan Huang and Qingzhen Xu (School of Computer Science, South China Normal University)

## Repository Structure

```text
.
├── report.pdf                         # Accompanying technical report (secondary tables, per-seed values, full hashes)
├── figures/                           # Scripts and JSON data to regenerate all paper (Figs. 1--4) and report figures
│   ├── fig_data.json
│   ├── make_figs.py                   # Generates Figs. 1--4 of the main manuscript
│   └── make_figs_report.py            # Generates secondary report figures (without overwriting paper figures)
├── dataset_ids/                       # Image-free benchmark item-ID lists (POPE-300 / TextVQA / GQA-300 formal)
├── preregistrations/                  # Byte-identical preregistration specs (Rounds 1--10) and SHA-256 lock files
│   ├── PREREG_SHA256.txt
│   └── round01--round10 specs & .sha256 files
├── code/                              # Evaluation, null-sampling, positive-control, attack, and statistical scripts
│   ├── shared_primitives/             # Shared LLaVA forward/decoder primitives and archived Exp7/Exp9/OneVision generators
│   ├── exp12_fastv_audit/             # Round 1 & Exp12B: FastV swap-matched nulls (Uniform/Band/Spatial) & budgets
│   ├── exp13_budget_gqa/              # Round 2: Null-Spatial budget sweeps and GQA evaluation
│   ├── exp14_clean_feature_and_bbox/  # Round 3: Clean-feature ExcessAC, benign noise, bbox localization, replays
│   ├── exp15_multiseed_and_internvl/  # Round 4: Seed-43 check, five noise seeds, InternVL3.5 FastV-sel
│   ├── exp16_caa_pope/                # Round 5: Official CAA audit on POPE
│   ├── exp17_hierarchical_bootstrap/  # Pure-CPU hierarchical image-and-seed bootstrap verification
│   ├── exp18_vtc_and_divprune/        # Rounds 6--7: VTC-AUDIT natural-shift replay (E0/E1) & DivPrune audit (E2a)
│   ├── exp19_null_alt_controls/       # Round 8: Null-Alt dose-response and DivPrune-sel positive controls
│   ├── exp20_eligibility/             # Round 9: Relaxed eligibility-rule audit across InternVL3.5, LLaVA-OV-2, Qwen3.5
│   └── exp21_cira_paper_and_port/     # Round 10: CIRA paper-layer (-1,-3,-5) audit, InternVL3.5 port, & interaction script
└── results/                           # Summary metrics JSON files across Exp12--Exp21 (including exp12_3 OneVision)
```

## Reproducing Paper and Report Figures

All figures in the manuscript and technical report can be regenerated directly from `figures/fig_data.json` without a GPU:

```bash
pip install matplotlib numpy
cd figures
python make_figs.py
python make_figs_report.py
```

`make_figs.py` writes the four main-paper figures (`fig_eligibility.pdf`, `fig_nulls.pdf`, `fig_overview.pdf`, `fig_budget_spatial.pdf`); `make_figs_report.py` writes secondary figures (`fig_excess_vs_damage.pdf`, `fig_budget.pdf`, `fig_overview_report.pdf`) without overwriting any main-paper figure.

## Software Environments and Running Code

GPU experiments ran on a single NVIDIA RTX 4090 (24 GB) across three environments:

| Rounds / Experiments | Python | PyTorch | Transformers | Notes |
|---|---|---|---|---|
| Rounds 1--5 (`exp12`--`exp16`, evaluation) | 3.12 | 2.7.1 | 5.21.1 | Version-checked in `code/exp12_fastv_audit/assets.py` |
| Round 5 (`exp16`, CAA attack generation) | 3.10 | CAA env | CAA pinned env | Isolated environment matching official CAA repository |
| Rounds 6--10 (`exp18`--`exp21`) | 3.12 | 2.8 | 5.14.1 | Matching VTC-AUDIT environment (`datasets==4.0.0`) |

When importing or running scripts from the repository root, include the shared and round-specific directories on `PYTHONPATH`, e.g.:

```bash
export PYTHONPATH="code/shared_primitives:code/exp12_fastv_audit:code/exp13_budget_gqa:$PYTHONPATH"
```

Note on early internal helper dependencies: `exp6_core.py`, `exp2_detector.py`, and `exp4_workflow.py` in `code/shared_primitives/` reference early internal helper modules (`migration`, `exp2_analysis`, and `exp4_eot`) not bundled here. While helper functions in `exp7_gen_attacks.py` and `exp9_gen_attacks.py` are imported by Rounds 3--4 scripts, their standalone main entry points invoke `exp6_core.py`. All main evaluation, null-sampling, statistical, and figure scripts (`exp12`--`exp21`) do not depend on those unbundled modules. Non-hashed scripts have had local server paths replaced with placeholders (`<WORK_ROOT>`, `<DATA_ROOT>`, `<CAA_ENV_ROOT>`, `<HF_MODELS_ROOT>`). Minor non-hashed release cleanups (raising standard Python exceptions instead of writing local halt files in `exp8_tcp_eval.py` and `exp9_eval.py`, and renaming a diagnostic field in `exp17`) do not alter numerical results.

## Preregistration Integrity and Result Notes

All ten preregistration specifications (including Round 3's Addendum A2 and Round 8's pre-revision v1.0 alongside v1.1) and the eight hash-locked scripts for Round 2 (`exp13a_null_spatial_budget.py`, `exp13b_prepare_gqa.py`) and Rounds 8--10 (`exp19_core.py`, `exp19_analyze.py`, `run_exp20.py`, `exp20_analyze.py`, `run_exp21.py`, `exp21_analyze.py`) are preserved byte-for-byte as archived before execution (protected by `.gitattributes` across operating systems).

- **Local hashes (not external registry timestamps):** Each SHA-256 digest verifies file integrity since locking on the experiment machine; preregistrations were not filed with an external third-party timestamp registry.
- **Verbatim headers:** Hash-locked specifications retain their original working-language notes and headers verbatim so SHA-256 verification succeeds unchanged (for example, `round06_PREREG_E1_v1.0.md` retains its pre-lock banner text in line 3 even though the file was frozen under `round06_PREREG_E1_v1.0.sha256` prior to GPU execution).
- **Table IV Exp21 interaction CIs:** The paired bootstrap interaction terms (`Excess - ExcessAC`) for Round 10 (`CIRA-R repl.`, `CIRA-P`, and `InternVL3.5 port`) are archived in `results/exp21_cira_paper_and_port/interactions_exp21.json`, computed from the Round 10 SQLite records via `code/exp21_cira_paper_and_port/compute_interactions_exp21.py`.

To verify all preregistration file digests:

```bash
cd preregistrations
sha256sum -c PREREG_SHA256.txt
```

## Datasets, Upstream Code, and Third-Party Licenses

No dataset images, model checkpoints, or third-party attack repositories are redistributed here. Large raw per-item SQLite databases and frozen perturbation tensors are archived separately and available from the authors upon request. To rerun GPU evaluations from scratch, obtain the original assets from their respective sources:

- **POPE / COCO val2014**: COCO annotations (CC BY 4.0) and val2014 images (Flickr Terms of Use). Item keys for our 300-image POPE cohort (1,800 items) and exploratory TextVQA subset (450 items) are listed in `dataset_ids/pope_300_ids.json`.
- **GQA** (testdev-balanced), **TextVQA**, and **ChartQA**: from their official benchmark releases. Item keys for our 300-image formal GQA cohort (1,722 non-existence yes/no items, `stage='exp13b'`) are listed in `dataset_ids/gqa_300_ids.json`.
- **VTC-AUDIT**: I. Li, *"VTC-AUDIT: An Interventional Reliability Audit for Visual-Token Compression under Paired Image Shifts,"* arXiv:2610.34545, public repository at `https://github.com/IsaacLi74/VTC-AUDIT` (commit `633b1bb34073400c88ee579471c9e9e0d6384ef7`). Portions of `code/exp18_vtc_and_divprune/prepare_e1_data.py` (dataset record formatting), `code/exp18_vtc_and_divprune/run_e1_model.py` (benchmark scoring and `VisualContext` helpers), and minor helper lines in `code/exp19_null_alt_controls/run_exp19.py` are adapted from that upstream repository for exact replay fidelity; `run_exp19.py` loads `divprune_order` dynamically via AST from a user-supplied local checkout (`VTC_AUDIT_NB`). Those upstream portions remain the property of their original author.
- **CIRA**: Q. Li et al., arXiv:2609.35002, official repository at `https://github.com/RainNight11/CIRA` (Apache License 2.0). Rounds 1--5 used commit `629b9d5` (released default layer `-2`); Round 7 (DivPrune, `exp18_vtc_and_divprune/run_e2a_divprune.py`) reused the frozen CIRA images from Rounds 1--5; Round 10 (Exp21) used commit `993eb9e5e5aaaf45b6a862da3c1032ffb0be03c4` for both the paper configuration (`-1, -3, -5`) and the released-default rerun (`-2`), with the pipeline replay confirming objective agreement within 3.85% (threshold 5%) and matching excess CSFR (+2.52 vs. +2.62 pp). Provenance metadata is recorded in `results/exp21_cira_paper_and_port/repro_metadata_exp21.json`.
- **CAA**: X. Zhang et al., arXiv:2601.12042v2, official repository at commit `72c7ef9` (default arguments).

Model checkpoints (`llava-hf/llava-1.5-7b-hf`, `OpenGVLab/InternVL3_5-8B-HF`, `lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct`, `Qwen/Qwen3.5-9B`, `openai/clip-vit-large-patch14-336`) are loaded from Hugging Face using the revisions pinned in each runner script. In hash-locked `code/exp21_cira_paper_and_port/run_exp21.py` (line 38), `CLIP_REV = "main"` resolved at runtime to commit `ce19dc912ca5cd21c8a653c79e251e808ccabcd1` (recorded in `results/exp21_cira_paper_and_port/repro_metadata_exp21.json`).

## License

Original evaluation, null-sampling, and plotting scripts authored for this study are released under the MIT License (see `LICENSE`). Underlying datasets, model weights, and third-party benchmark/attack implementations (including portions adapted from VTC-AUDIT, DivPrune, FastV, VisionZip, CIRA, and CAA) remain governed by their respective upstream rights and licenses.
