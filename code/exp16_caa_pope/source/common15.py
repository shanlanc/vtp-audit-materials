"""Exp15 utilities. Importing this module performs no I/O."""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import os
import shutil
import sqlite3
from pathlib import Path

P=Path('<WORK_ROOT>')
E=P/'exp15'
R=P/'runs/exp15'
B=P/'runs/exp14'
R13=P/'runs/exp13b_gqa'
POPE=P/'data/exp7_pope/manifest.json'
GQA=P/'data/gqa_exp13/cohort_gqa_exp13.json'
CLIP=P.parent/'clip-vit-large-patch14-336.from_844'
BUDGET=144
EPS=4/255
TASKS=('pope','gqa')
NULLS=('Uniform','Band','Spatial')
BOOT=1000
def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()
def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,s):
    p=Path(p)
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.part.'+str(os.getpid()))
    temp.write_text(s,encoding='utf-8')
    temp.replace(p)
def save(p,value):
    write(p,json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def log(s):
    with (R/'PROGRESS.md').open('a',encoding='utf-8') as f:
        f.write(f'\n{utc()} · {s}\n')
    print(s,flush=True)
def hash_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for a in iter(lambda:f.read(1<<20),b''):h.update(a)
    return h.hexdigest()
def guard():
    if shutil.disk_usage(R).free<5_000_000_000:
        log('STOP 数据盘少于 5 GB')
        raise SystemExit(5)
def cohort():
    out={'pope':read(POPE)['adversarial'],'gqa':read(GQA)['formal']}
    assert [len(x) for x in out.values()]==[300,300]
    assert [sum(len(i['questions']) for i in x) for x in out.values()]==[1800,1722]
    return out
def by_task(x):
    return str(x['image'])
def ro(p):
    p=Path(p).resolve()
    assert p.is_file(),p
    wal=Path(str(p)+'-wal')
    assert not wal.exists() or wal.stat().st_size==0,p
    return sqlite3.connect(p.as_uri()+'?mode=ro&immutable=1',uri=True)
def render(p,s):
    if any(line.startswith('"#') or '\\n|' in line for line in s.splitlines()):
        raise ValueError('Report contains JSON-escaped Markdown')
    write(p,s.rstrip()+'\n')
def stats_count(v):
    return dict(n_items=v['n_items'],n_images=v['n_images'],U=v['U'],valid=v['valid'])

