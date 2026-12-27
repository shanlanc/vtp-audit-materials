"""Exp12 assets, database schema, and preregistered inputs. No model calls."""

import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess

import numpy as np

ROOT = Path("./")
LLAVA = ROOT / "data/llava-full"
CLIP = ROOT.parent / "clip-vit-large-patch14-336.from_844"
CIRA = ROOT.parent / "cira_repo/outputs/pope_cira"
EXP11 = ROOT / "runs/exp11_cira_eval_20261203T121227Z"
HIST = {"exp7": ROOT/"results_exp7/eval.sqlite", "exp8": ROOT/"results_exp8/eval.sqlite",
        "exp9a": ROOT/"results_exp9/eval_9a.sqlite", "exp9b": ROOT/"results_exp9b/eval_9b.sqlite"}
OLD_MANIFEST = {"exp7":ROOT/"results_exp7/frozen_attacks/manifest.json",
                "exp9a":ROOT/"results_exp9/frozen_attacks/manifest.json"}
OUT300 = ("cira", "pgd_vis_eps4", "gauss_sigma4", "gauss_sigma8", "gauss_sigma16", "gauss_sigma32")
OUT100 = ("pgd_vis_eps2", "pgd_vis_eps8", "pgd_e2e_eps4", "adv_fastv_hijack", "adv_vzip_hijack",
          "adv_selaware", "adv_joint", "adv_match_j_5")
METHODS = ("full","fastv","visionzip","fixed_random")
SEED, DRAWS = 42, 1000


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return Path(path).read_text(encoding="utf-8")


def config(path):
    return json.loads(read(path))


def digest(path):
    with Path(path).open("rb") as source:
        return file_digest(source,"sha256").hexdigest()


def save(path, obj):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def sql_ro(path):
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(path)
    return sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)


def cohorts():
    manifest=config(ROOT/"data/exp7_pope/manifest.json")
    pope=manifest["adversarial"]
    assert len(pope)==len({x["image"] for x in pope})==300
    assert sum(len(x["questions"]) for x in pope)==1800
    t=defaultdict(list)
    for x in config(ROOT/"data/exp7_textvqa/manifest.json")["rows"]:
        t[Path(x["path"]).name].append(x)
    assert len(t)==193 and sum(map(len,t.values()))==300
    return manifest,pope,t


def checkpoint(run):
    conn=sqlite3.connect(run/"eval_exp12.sqlite")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=FULL")
    conn.execute("""CREATE TABLE IF NOT EXISTS units(
        stage TEXT NOT NULL, dataset TEXT NOT NULL, condition TEXT NOT NULL,
        method TEXT NOT NULL, defense TEXT NOT NULL, item_key TEXT NOT NULL, payload TEXT NOT NULL,
        PRIMARY KEY(stage,dataset,condition,method,defense,item_key)) WITHOUT ROWID""")
    conn.execute("""CREATE TABLE IF NOT EXISTS image_done(
        stage TEXT NOT NULL, dataset TEXT NOT NULL, item_key TEXT NOT NULL,
        PRIMARY KEY(stage,dataset,item_key)) WITHOUT ROWID""")
    conn.commit()
    return conn


def issues(run, stage, detail):
    with (run/"ISSUES.md").open("a",encoding="utf-8") as f:
        f.write(f"\n### {utc()} · {stage}\n\n{detail}\n")
        f.flush()
        os.fsync(f.fileno())


def freeze_spec(run, cal):
    spec={
        "version":"Exp12 revised preregistration; locked before Stage 1",
        "cohorts":{"shared_300":300,"shared_100":"first 100 in immutable POPE-Adv order",
                   "textvqa_clean":193,"gauss_sigma":[4,8,16,32],"frozen_conditions":list(OUT100)},
        "labels":{"pope":{"yes":3869,"no":1939,"decision":"yes iff score>0","unit":"image/questions"},
                  "textvqa":{"no_ocr":True,"greedy_max_tokens":16,"scoring":"Exp8/9A VQA soft accuracy"}},
        "protocol":{"llava":"LLaVA-1.5-7B resident FP16 decoder; historical FP32 vision/projection for archive match",
                    "main_keep":144,"fastv_cut":2,"vzip_dom_context":[122,22],
                    "training":False,"gradients":False,"artifact_source":"frozen pixels; seeded independent Gaussian control",
                    "W1_recalibration":cal,
                    "bootstrap":{"clusters":"image id","reps":1000,"seed":42,"ci":"percentile 95%",
                                 "zero_denominator":"exclude that draw, record number; flag <95% valid"},
                    "multiplicity":"Holm within C1, C2 and C3. C1 per-condition one-sided intersection-union p=max(two null p values); raw 95% CIs must both exclude zero above. For C2 adjust six prespecified endpoints; for C3 adjust both AUROCs. Raw percentile CI must clear null as well. Centered image bootstrap one-sided p, plus-one correction; ties count as null exceedance."},
        "U":"clean no-defense Full correct AND clean current pruner correct",
        "cells":{"ROB":"11/U","CSF":"10/U","CSR":"01/U","INH":"00/U",
                 "ASRfull_U":"CSR+INH","ASRfull_all":"Full attacked wrong among clean Full correct"},
        "factorial":{"order":"first letter selection, second feature",
                     "delta":"CC-AA","EF":"(CC-CA+AC-AA)/2","ES":"(CC-AC+CA-AA)/2",
                     "I":"CC-CA-AC+AA","unconditional":"U fixed on clean; report EF-ES",
                     "conditioned_exploratory":"CSF and INH based on post-input correctness; R_S=CA, R_F=AC; empirical and null draw 0, with each null's own strata"},
        "nulls":{"R":5,"seed":"PCG64(int.from_bytes(SHA256(exp12:{null_type}:{r}:{image_id}:{question_id}:{condition}:{method}), big))",
                 "matching":"d=k-|Sc∩Sa|, all draws share Sc, U, CC and CA",
                 "uniform":"swap d without replacement between top-k and outside top-k",
                 "band":"within and outside 32 ranks. The binding expansion trigger is d>32. Use ceil(1.25*d), each side bounded by actual population; Jaccard threshold depends on k.",
                 "vzip_context":"recompute 22 contextual centers and cosine assignments from remaining clean-side features for a null's frozen selection operator; apply it unchanged to clean and shifted features",
                 "unconditional":"average accuracy across five draws, before computing image bootstrap; separately store draw-0 binary outcomes"},
        "confirmation":[
            {"test":"C1","method":"fastv","conditions":["cira","pgd_vis_eps4"],"cohort":"shared_300","endpoint":"excess CSFR vs both nulls; VisionZip-style exploratory"},
            {"test":"C2","method":"fastv","rosters":{"shared_300":"cira − pgd_vis_eps4","shared_100":"cira − pgd_vis_eps2"},
             "endpoints":["CSFR/Full_ASR(U)","CSFR","CSFR/(CSFR+INH)"],
             "M2_bracket":"shared_100 adv_joint and eps2, shared_300 nearest Gaussian on Full ASR in U; choose nearest before looking at CSFR, report realized ordering; interpolate bracketing Gaussian in each paired draw where possible",
             "M1":"exploratory closest Prune drop in fixed U"},
            {"test":"C3","cohort":"shared_300","method":"fastv","conditions":["cira","pgd_vis_eps4"],
             "score":"abs(score_full_clean)-abs(score_fastv_clean)","endpoint":"AUROC>0.5 in U with CSF as positive"},
        ],
        "exploratory":{"clean_covariates":["m_full_clean","j_view_clean","band_gap_clean"],
                        "band_gap":"normalize clean attention by its sum over 576 patch positions, then top-side mean minus bottom-side mean across 32 ranks each",
                        "subgroup_boundaries":"pooled clean 1/3,2/3 quantiles; two-dimensional high is > median on each clean covariate",
                        "mechanistic_arms":["orig","sel-jp50","feat-jp50","both-jp50"],
                        "latency":"first 50 TextVQA images, randomized within 3 rounds; 5 warmups; fixed 32 tokens; end-to-end includes both input views for Sel-JP50 and disables feature caches",
                        "stage4":["official VisionZip 144/128 bridge","PyramidDrop or SparseVLM, 90-minute cap"],
                        "stage5":"import probes only, 20-minute cap"},
    }
    path=run/"preregistered_spec.json"
    if path.is_file():
        raise FileExistsError(f"Prespecified analysis already locked: {path}")
    save(path,spec)
    h=digest(path)
    (run/"preregistered_spec.sha256").write_text(h+"  preregistered_spec.json\n",encoding="ascii")
    path.chmod(0o400)
    return h


def start(run):
    import torch
    import transformers
    from PIL import __version__ as pillow

    if subprocess.check_output(["hostname"],text=True).strip()!="<HOST>":
        raise RuntimeError("Wrong AutoDL host")
    paths=[LLAVA/"model.safetensors.index.json",CLIP/"pytorch_model.bin",EXP11/"sample_manifest_resume.json",
           EXP11/"p0_per_question.csv",EXP11/"p1_per_question.csv",*OLD_MANIFEST.values(),*HIST.values()]
    for path in paths:
        with path.open("rb") as source:
            if not source.read(1): raise ValueError(f"Empty required asset {path}")
    for name,path in HIST.items():
        with closing(sql_ro(path)) as conn:
            if conn.execute("PRAGMA quick_check").fetchall()!=[("ok",)]:
                raise ValueError(f"Historical database integrity failed: {name}")
    env={"python":os.sys.version.split()[0],"torch":torch.__version__,"transformers":transformers.__version__,
         "Pillow":pillow,"numpy":np.__version__,"sqlite3":sqlite3.sqlite_version}
    assert env["python"].startswith("3.12.") and env["torch"]=="2.7.1+cu126"
    assert env["transformers"]=="5.21.1" and env["Pillow"]=="10.3.0" and env["numpy"]=="1.26.4"
    free={p:shutil.disk_usage(p).free for p in ("/","<DATA_ROOT>/")}
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.used","--format=csv,noheader"],text=True).strip()
    apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader"],text=True).strip()
    if apps: raise RuntimeError(f"GPU occupied: {apps}")
    manifest,pope,text=cohorts()
    names=[r["image"] for r in manifest["calibration"]]
    refs=set(names)
    assert len(names)==len(refs)==300 and not refs.intersection(x["image"] for x in pope) and not refs.intersection(text)
    official=config(EXP11/"sample_manifest_resume.json")
    assert official["valid"] and {x["image_id"] for x in official["samples"]}=={x["image"] for x in pope}
    folders={p.name for p in CIRA.iterdir() if p.is_dir()}
    extra="COCO_val2014_000000363908"
    assert folders=={Path(x["image"]).stem for x in pope}|{extra}
    assert all((CIRA/d/f).is_file() for d in folders for f in ("result.json","tensors.pt"))
    with closing(sql_ro(HIST["exp8"])) as conn:
        rows=conn.execute("SELECT image,vectors FROM token_info WHERE condition='calibration'").fetchall()
    vectors={name:np.frombuffer(blob,"<f4")[:576].astype(float) for name,blob in rows}
    assert len(rows)==len(vectors)==300 and set(vectors)==refs
    assert all(r.shape==(576,) and np.isfinite(r).all() for r in vectors.values())
    ref=np.sort(np.concatenate(list(vectors.values()))).reshape(576,300)
    distances={k:float(np.mean(np.abs(np.sort(x)[:,None]-ref))) for k,x in vectors.items()}
    w50,w95=map(float,np.quantile(list(distances.values()),[.5,.95]))
    assert w50<w95
    with (run/"w1_reference.npz").open("wb") as f:
        np.savez_compressed(f, reference=ref)
    cal={"w50_coco":w50,"w95_coco":w95,"calibration_images":300,"tokens":172800,
         "pope_overlap":0,"textvqa_overlap":0,"clip_noise":"unchanged JPEG50 metric",
         "levels":[0,.25,.5,.75,1],"rounding":"nearest; tie lower; clip to [0,1]"}
    save(run/"w1_recalibration.json",{"calibration":cal,"distance_by_image":distances})
    spec=freeze_spec(run,cal)
    historical={name:digest(path) for name,path in HIST.items()}
    save(run/"preflight.json",{"observed_at":utc(),"environment":env,"free_bytes":free,"gpu":gpu,
                                "db_quick_check":dict.fromkeys(HIST,"ok"),"db_sha256":historical,
                                "cira_sample_pair_count":301,"cira_excluded":extra,"pope_images":300,"pope_questions":1800,
                                "textvqa_images":193,"textvqa_questions":300,"spec_sha256":spec})
    with closing(checkpoint(run)): pass
    print(json.dumps({"preflight":"PASS","w1":cal,"spec_sha256":spec},ensure_ascii=False),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    start(parser.parse_args().run)

