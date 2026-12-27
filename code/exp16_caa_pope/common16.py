"""Exp16 utilities, mirroring Exp15 common15.py. Importing performs no I/O."""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

P = Path('<WORK_ROOT>')
E16 = P / 'exp16'
R16 = P / 'runs/exp16'
E15 = P / 'exp15'
R15 = P / 'runs/exp15'
R14 = P / 'runs/exp14'
R13 = P / 'runs/exp13b_gqa'
CAA_REPO = Path('<DATA_ROOT>/caa_repo')
CAA_ENV = Path('<DATA_ROOT>/envs/caa')
POPE = P / 'data/exp7_pope/manifest.json'
GQA = P / 'data/gqa_exp13/cohort_gqa_exp13.json'
CLIP = P.parent / 'clip-vit-large-patch14-336.from_844'
LLAVA_FULL = P / 'data/llava-full'
BUDGET = 144
TASKS = ('pope', 'gqa')
NULLS = ('Uniform', 'Band', 'Spatial')
BOOT = 1000
MAX_GPU_HOURS = float(os.environ.get('MAX_GPU_HOURS', '12'))

if str(E15) not in sys.path:
    sys.path.insert(0, str(E15))


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, s: str):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + '.part.' + str(os.getpid()))
    temp.write_text(s, encoding='utf-8')
    temp.replace(p)


def save(p, value):
    write(p, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def log(s: str):
    with (R16 / 'PROGRESS.md').open('a', encoding='utf-8') as f:
        f.write(f'\n{utc()} · {s}\n')
    print(s, flush=True)


def hash_file(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for a in iter(lambda: f.read(1 << 20), b''):
            h.update(a)
    return h.hexdigest()


def guard():
    if shutil.disk_usage(R16).free < 5_000_000_000:
        log('STOP 数据盘少于 5 GB')
        raise SystemExit(5)


def cohort():
    out = {'pope': read(POPE)['adversarial'], 'gqa': read(GQA)['formal']}
    assert [len(x) for x in out.values()] == [300, 300]
    assert [sum(len(i['questions']) for i in x) for x in out.values()] == [1800, 1722]
    return out


def ro(p):
    p = Path(p).resolve()
    assert p.is_file(), p
    wal = Path(str(p) + '-wal')
    assert not wal.exists() or wal.stat().st_size == 0, p
    return sqlite3.connect(p.as_uri() + '?mode=ro&immutable=1', uri=True)


def render(p, s: str):
    if any(line.startswith('"#') or '\\n|' in line for line in s.splitlines()):
        raise ValueError('Report contains JSON-escaped Markdown')
    write(p, s.rstrip() + '\n')


def gpu_seconds_used() -> float:
    sp = R16 / 'status.json'
    if not sp.exists():
        return 0.0
    st = read(sp).get('tasks', {})
    total = 0.0
    for k, v in st.items():
        if k in ('s1_caa_setup', 's2_caa_pilot', 's3_caa_pope', 's4_caa_gqa'):
            total += float(v.get('seconds', 0.0))
    return total
