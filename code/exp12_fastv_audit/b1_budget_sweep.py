"""B1: Compression-Ratio Phase Transition Sweep (k in {288, 192, 144, 128, 96, 64}) on POPE shared_300."""
import argparse
from contextlib import ExitStack, closing
from pathlib import Path
import time
import numpy as np
import torch

from common_12b import (
    NULLS, OVZ_BUDGETS, ROOT, FrozenImages, Resident, Rows12B, checkpoint_12b, cohorts,
    ovz_build_op, ovz_extract_clip, ovz_render, pdrop_native_and_orders, pdrop_replay_batch,
     save, sample_dual_nulls, sample_pdrop_nulls, score_array, solve_pdrop_schedule,
    verify_official_visionzip_smoke,
)

BUDGETS = (288, 192, 144, 128, 96, 64)
CONDS = ("cira", "pgd_vis_eps4", "gauss_sigma16")


def put_pope(rows: Rows12B, cond: str, method: str, arm: str, item: dict, logits: np.ndarray, meta_list=None):
    vals = score_array(logits)
    name = item["image"]
    for idx, (q, val, raw) in enumerate(zip(item["questions"], vals, logits, strict=True)):
        qid = str(q["question_id"])
        sc = float(val)
        pred = "yes" if sc > 0 else "no"
        extra = {} if meta_list is None else (meta_list[idx] if isinstance(meta_list, list) else meta_list)
        rows.put(cond, method, arm, f"{name}|{qid}", {
            "image_id": name, "question_id": qid, "label": q["label"],
            "logit_yes": float(raw[0]), "logit_no": float(raw[1]),
            "score": sc, "pred": pred, "correct": int(pred == q["label"]),
            **extra,
        })


@torch.inference_mode()
def extract_view_bundle(engine: Resident, layout, qs, px: torch.Tensor, schedules: dict):
    """Extract everything needed for Full, FastV(all k), Official-VisionZip(all k), and PDrop(all k) on one view."""
    hidden_ovz, metric_ovz, _, order_ovz = ovz_extract_clip(engine, px)
    # Penultimate patch hidden states [576, 1024] -> projected [576, 4096]
    z_full = engine.core.multi_modal_projector(hidden_ovz[0, 1:])
    prefix_state, fastv_rank = engine.prefix(layout, z_full)
    fastv_order = torch.argsort(fastv_rank, dim=-1, descending=True, stable=True).cpu().numpy()  # [6, 576]

    full_logits = engine.full(layout, z_full)
    fastv_choices = {f"fastv_{k}": fastv_order[:, :k] for k in BUDGETS}
    fastv_scores = engine.fastv_forward(layout, prefix_state, fastv_choices)

    ovz_ops = {}
    ovz_scores = {}
    for k in BUDGETS:
        dom, ctx = OVZ_BUDGETS[k]
        op = ovz_build_op(metric_ovz, order_ovz[:dom - 1], ctx)
        ovz_ops[k] = op
        ovz_scores[k] = engine.zipped(qs, ovz_render(engine, hidden_ovz, op))

    pdrop_info = {}
    for k, sched in schedules.items():
        sc_logits, orders, selected = pdrop_native_and_orders(engine, layout, z_full, tuple(sched["schedule"]), tuple(sched["cuts"]))
        pdrop_info[k] = {"logits": sc_logits, "orders": orders, "selected": selected}

    return {
        "hidden_ovz": hidden_ovz, "metric_ovz": metric_ovz, "order_ovz": order_ovz,
        "z_full": z_full, "prefix_state": prefix_state, "fastv_order": fastv_order,
        "full_logits": full_logits, "fastv_scores": fastv_scores,
        "ovz_ops": ovz_ops, "ovz_scores": ovz_scores, "pdrop": pdrop_info,
    }


@torch.inference_mode()
def run_b1(run: Path, smoke_only: bool = False):
    _, pope, _ = cohorts()
    schedules = {k: solve_pdrop_schedule(k) for k in BUDGETS}
    save(run / "b1_pdrop_schedules.json", {str(k): v for k, v in schedules.items()})

    with torch.inference_mode(), ExitStack() as stack:
        engine = Resident([q["text"] for q in pope[0]["questions"]], stack)
        source = FrozenImages()

        # Smoke Gate 1: Official VisionZip vs standalone CLIP external/VisionZip
        ovz_smoke = verify_official_visionzip_smoke(engine, pope, budgets=(144, 128, 64))
        # Smoke Gate 2: PDrop native vs CC replay exact 0.0 diff on 5 images across k in (144, 64)
        pdrop_smoke = []
        for item in pope[:5]:
            qs = [q["text"] for q in item["questions"]]
            lay = engine.layout(qs)
            px = engine.pixels(ROOT / item["path"])
            hidden_ovz, _, _, _ = ovz_extract_clip(engine, px)
            z = engine.core.multi_modal_projector(hidden_ovz[0, 1:])
            for k in (144, 64):
                sch = schedules[k]
                nat_logits, _, sel = pdrop_native_and_orders(engine, lay, z, tuple(sch["schedule"]), tuple(sch["cuts"]))
                rep_logits = pdrop_replay_batch(engine, lay, z, {"CC": tuple(sel)}, tuple(sch["cuts"]))["CC"]
                diff = float(np.max(np.abs(score_array(nat_logits) - score_array(rep_logits))))
                flips = int(np.count_nonzero((score_array(nat_logits) > 0) != (score_array(rep_logits) > 0)))
                pdrop_smoke.append({"image": item["image"], "k": k, "max_diff": diff, "flips": flips})
                if diff > 1e-4 or flips > 0:
                    raise ValueError(f"PDrop replay smoke failed: diff={diff}, flips={flips}")
        save(run / "b1_smoke.json", {"passed": True, "ovz_smoke": ovz_smoke, "pdrop_smoke": pdrop_smoke})
        print("B1 smoke PASSED (Official-VisionZip & PDrop exact 0.0 replay)", flush=True)
        if smoke_only:
            return

        t0 = time.time()
        with closing(checkpoint_12b(run)) as conn:
            rows = Rows12B(conn, "B1", "pope")
            for idx, item in enumerate(pope, 1):
                img = item["image"]
                if rows.done(img):
                    continue
                qs = [q["text"] for q in item["questions"]]
                lay = engine.layout(qs)
                qids = [str(q["question_id"]) for q in item["questions"]]

                base = {}
                for c_key in ("clean", "cira_clean"):
                    b = extract_view_bundle(engine, lay, qs, source.read(img, c_key, engine, item["path"]), schedules)
                    base[c_key] = b
                    put_pope(rows, c_key, "full", "orig", item, b["full_logits"])
                    for k in BUDGETS:
                        put_pope(rows, c_key, f"fastv_k{k}", "orig", item, b["fastv_scores"][f"fastv_{k}"])
                        put_pope(rows, c_key, f"ovz_k{k}", "orig", item, b["ovz_scores"][k])
                        put_pope(rows, c_key, f"pdrop_k{k}", "orig", item, b["pdrop"][k]["logits"])

                for cond in CONDS:
                    a = extract_view_bundle(engine, lay, qs, source.read(img, cond, engine, item["path"]), schedules)
                    c = base["cira_clean" if cond == "cira" else "clean"]
                    put_pope(rows, cond, "full", "orig", item, a["full_logits"])

                    # 1) FastV across all 6 budgets batched in a single pass per feature side!
                    f_c_choices = {}
                    f_a_choices = {}
                    f_metas = {}
                    for k in BUDGETS:
                        cf = c["fastv_order"][:, :k]
                        af = a["fastv_order"][:, :k]
                        f_c_choices[f"AC_k{k}"] = af
                        f_a_choices[f"CA_k{k}"] = cf
                        meta_k = []
                        null_stacks = {}
                        base_band = min(32, max(1, k // 2))
                        for qi, qid in enumerate(qids):
                            picks, m = sample_dual_nulls(
                                c["fastv_order"][qi], af[qi], k,
                                f"b1:fastv:{k}:{img}:{qid}:{cond}", reps=5, base_band=base_band
                            )
                            meta_k.append(m)
                            for nk, sel in picks.items():
                                null_stacks.setdefault(nk, []).append(sel)
                        f_metas[k] = meta_k
                        for (kind, rep), arr in null_stacks.items():
                            stacked = np.stack(arr)
                            f_c_choices[f"N_{k}_{kind}_{rep}"] = stacked
                            f_a_choices[f"N_{k}_{kind}_{rep}"] = stacked

                    f_res_c = engine.fastv_forward(lay, c["prefix_state"], f_c_choices)
                    f_res_a = engine.fastv_forward(lay, a["prefix_state"], f_a_choices)
                    for k in BUDGETS:
                        mname = f"fastv_k{k}"
                        put_pope(rows, cond, mname, "CC", item, c["fastv_scores"][f"fastv_{k}"], f_metas[k])
                        put_pope(rows, cond, mname, "AA", item, a["fastv_scores"][f"fastv_{k}"], f_metas[k])
                        put_pope(rows, cond, mname, "AC", item, f_res_c[f"AC_k{k}"], f_metas[k])
                        put_pope(rows, cond, mname, "CA", item, f_res_a[f"CA_k{k}"], f_metas[k])
                        for kind in NULLS:
                            for rep in range(5):
                                put_pope(rows, cond, mname, f"{kind}:{rep}:AC", item, f_res_c[f"N_{k}_{kind}_{rep}"], f_metas[k])
                                put_pope(rows, cond, mname, f"{kind}:{rep}:AA", item, f_res_a[f"N_{k}_{kind}_{rep}"], f_metas[k])

                    # 2) Official-VisionZip across all 6 budgets (image-level operator -> shared across 6 questions!)
                    for k in BUDGETS:
                        mname = f"ovz_k{k}"
                        dom, ctx = OVZ_BUDGETS[k]
                        dom_num = dom - 1
                        picks_ovz, m_ovz = sample_dual_nulls(
                            c["order_ovz"], a["order_ovz"][:dom_num], dom_num,
                            f"b1:ovz:{k}:{img}:img:{cond}", reps=5, base_band=min(32, max(1, dom_num // 2))
                        )
                        ca_logits = engine.zipped(qs, ovz_render(engine, a["hidden_ovz"], c["ovz_ops"][k]))
                        ac_logits = engine.zipped(qs, ovz_render(engine, c["hidden_ovz"], a["ovz_ops"][k]))
                        put_pope(rows, cond, mname, "CC", item, c["ovz_scores"][k], m_ovz)
                        put_pope(rows, cond, mname, "AA", item, a["ovz_scores"][k], m_ovz)
                        put_pope(rows, cond, mname, "CA", item, ca_logits, m_ovz)
                        put_pope(rows, cond, mname, "AC", item, ac_logits, m_ovz)
                        for (kind, rep), sel_dom in picks_ovz.items():
                            op_null = ovz_build_op(c["metric_ovz"], sel_dom, ctx)
                            nc_logits = engine.zipped(qs, ovz_render(engine, c["hidden_ovz"], op_null))
                            na_logits = engine.zipped(qs, ovz_render(engine, a["hidden_ovz"], op_null))
                            put_pope(rows, cond, mname, f"{kind}:{rep}:AC", item, nc_logits, m_ovz)
                            put_pope(rows, cond, mname, f"{kind}:{rep}:AA", item, na_logits, m_ovz)

                    # 3) PDrop across all 6 budgets (batched replay per budget)
                    for k in BUDGETS:
                        mname = f"pdrop_k{k}"
                        sch = schedules[k]
                        c_pd, a_pd = c["pdrop"][k], a["pdrop"][k]
                        c_tup = tuple(c_pd["selected"])
                        a_tup = tuple(a_pd["selected"])
                        pd_c_named = {"AC": a_tup}
                        pd_a_named = {"CA": c_tup}
                        meta_pd = []
                        by_nr = {}
                        for qi, qid in enumerate(qids):
                            c_ord_q = [c_pd["orders"][s][qi] for s in range(3)]
                            a_sel_q = [a_pd["selected"][s][qi] for s in range(3)]
                            ntups, mp = sample_pdrop_nulls(c_ord_q, a_sel_q, sch["schedule"], f"b1:pdrop:{k}:{img}:{qid}:{cond}", reps=5)
                            meta_pd.append(mp)
                            for nr_key, tup in ntups.items():
                                by_nr.setdefault(nr_key, [[], [], []])
                                for s in range(3):
                                    by_nr[nr_key][s].append(tup[s])
                        for (kind, rep), slist in by_nr.items():
                            tup_b = tuple(np.stack(slist[s]) for s in range(3))
                            pd_c_named[f"N_{kind}_{rep}"] = tup_b
                            pd_a_named[f"N_{kind}_{rep}"] = tup_b

                        res_pd_c = pdrop_replay_batch(engine, lay, c["z_full"], pd_c_named, tuple(sch["cuts"]))
                        res_pd_a = pdrop_replay_batch(engine, lay, a["z_full"], pd_a_named, tuple(sch["cuts"]))
                        put_pope(rows, cond, mname, "CC", item, c_pd["logits"], meta_pd)
                        put_pope(rows, cond, mname, "AA", item, a_pd["logits"], meta_pd)
                        put_pope(rows, cond, mname, "AC", item, res_pd_c["AC"], meta_pd)
                        put_pope(rows, cond, mname, "CA", item, res_pd_a["CA"], meta_pd)
                        for kind in NULLS:
                            for rep in range(5):
                                put_pope(rows, cond, mname, f"{kind}:{rep}:AC", item, res_pd_c[f"N_{kind}_{rep}"], meta_pd)
                                put_pope(rows, cond, mname, f"{kind}:{rep}:AA", item, res_pd_a[f"N_{kind}_{rep}"], meta_pd)

                rows.mark(img)
                if idx % 20 == 0 or idx == len(pope):
                    conn.commit()
                    elapsed = time.time() - t0
                    print(f"[B1] Committed {idx}/{len(pope)} images ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    run_b1(args.run, args.smoke)
