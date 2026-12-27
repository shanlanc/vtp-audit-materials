"""Fetch exactly one model with per-file verification, rooted under runs/exp14."""
from stats_d import *
import requests,subprocess,shutil,concurrent.futures,threading
X=R/'xmodel'
target=X/'InternVL3_5-8B'
target.mkdir(exist_ok=True)
name='OpenGVLab/InternVL3_5-8B'
hfsha='9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79'
expected=['8948bf3bae28444c3a5f9120429acff1121ff3716b5f5e4a5041d511cab0bd12','0646e5f2b3a811150998a7cb47bbbd38d5e812b2f2be365a2f6fe52c5c789c13','e834ec95e94830b3da4a23df06abc296ba48756589eec359bdbfcc541358721a','8c33a67f6ea2cc5c35fd631a763d70b52e4b132e12ca331c1767c0a95326840e']
def get(url):
    for k in range(5):
        try:
            s=requests.get(url,timeout=25);s.raise_for_status();return s.json()
        except Exception:
            if k==4:raise
            time.sleep(4*(k+1))
def skip():
    save(X/'status.json',dict(status='SKIPPED_DISK',free=shutil.disk_usage(X).free,utc=utc()))
    log('X′ SKIPPED_DISK · 单份权重加 5 GB 安全余量放不下。');raise SystemExit(21)
def safe(p):
    assert target.resolve() in p.resolve().parents and p.is_file() and not p.is_symlink()
    p.unlink()
class DownloadSpaceExhausted(Exception):
    pass

def reserve():
    if shutil.disk_usage(X).free<5_100_000_000:
        raise DownloadSpaceExhausted
def download(f):
    p=target/f['Path']
    assert p.parent==target
    length=f['Size']
    if p.is_file():
        if sha(p)==f['Sha256']:return
        raise ValueError('hash mismatch '+p.name)
    temp=p.with_suffix(p.suffix+'.incomplete')
    for trial in range(8):
        reserve()
        size=temp.stat().st_size if temp.exists() else 0
        if size==length:
            if sha(temp)==f['Sha256']:
                temp.rename(p); print(utc(),p.name,length,'verified');return
            safe(temp); size=0
        try:
            url=f'https://modelscope.cn/models/{name}/resolve/master/{p.name}'
            with requests.get(url,stream=True,timeout=(15,75),headers={'Range':f'bytes={size}-'} if size else {}) as r:
                r.raise_for_status()
                if r.status_code==206: assert r.headers['Content-Range'].startswith('bytes '+str(size)+'-')
                elif size:size=0
                with temp.open('ab' if size else 'wb') as file:
                    for b in r.iter_content(2**20):
                        reserve()
                        if b: file.write(b)
                        if file.tell()>length:raise ValueError('size mismatch')
            assert temp.stat().st_size==length and sha(temp)==f['Sha256']
            temp.rename(p);print(utc(),p.name,length,'verified');return
        except DownloadSpaceExhausted:
            raise
        except Exception as exc:
            print('retry',p.name,trial,type(exc).__name__)
            if trial==7:raise
            time.sleep(4*(1+trial))
def main():
    assert (R/'e1/REPORT_e1.md').is_file()
    assert sha(P/'PREREG_exp14_addendum_A2.md')==(R/'PREREG_exp14_addendum_A2.sha256').read_text().split()[0]
    files=get('https://modelscope.cn/api/v1/models/'+name+'/repo/files?Revision=master&Recursive=true')['Data']['Files']
    files=[r for r in files if Path(r['Path']).suffix in ('.json','.txt','.py','.jinja','.safetensors')]
    assert [f['Sha256'] for f in sorted(files,key=lambda f:f['Path']) if f['Path'].endswith('.safetensors')]==expected
    need=sum(max(0,f['Size']-sum(t.stat().st_size for t in [target/f['Path'],target/(f['Path']+'.incomplete')] if t.is_file())) for f in files)
    if shutil.disk_usage(X).free<need+5_500_000_000:skip()
    save(X/'download_plan.json',dict(repo=name,HF_revision=hfsha,MS_files=files,total=sum(f['Size'] for f in files)))
    ok=False
    if not list(target.glob('*.safetensors*')) and not list(target.glob('*.incomplete')):
        env=os.environ.copy()
        env.update(HF_HOME=str(X/'hf_cache'),HF_ENDPOINT='https://hf-mirror.com',HF_HUB_OFFLINE='0',HF_HUB_DISABLE_XET='1',HF_HUB_DOWNLOAD_TIMEOUT='45',HF_HUB_ETAG_TIMEOUT='10',HF_HUB_DISABLE_PROGRESS_BARS='1')
        cmd=[sys.executable,'-c','from huggingface_hub import snapshot_download; import sys; snapshot_download(sys.argv[1],revision=sys.argv[2],local_dir=sys.argv[3],allow_patterns=sys.argv[4:],max_workers=2)',name,hfsha,str(target)]+[r['Path'] for r in files]
        proc=subprocess.Popen(cmd,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        prev=-1; at=time.monotonic()
        while proc.poll() is None:
            if shutil.disk_usage(X).free<5_250_000_000:proc.terminate();proc.wait();skip()
            size=sum(p.stat().st_size for p in target.rglob('*') if p.is_file() and p.exists())
            if size>prev:prev=size;at=time.monotonic()
            if time.monotonic()-at>150:proc.terminate();proc.wait();break
            time.sleep(4)
        print('hf result',proc.returncode)
        ok=proc.returncode==0 and all((target/r['Path']).is_file() for r in files)
    # Only task-owned partial downloads, never the global HF cache.
    for f in (target/'.cache').rglob('*.incomplete'):safe(f)
    if not ok:
        print('ModelScope fallback, one local directory')
        for r in files:
            p=target/r['Path']
            if p.exists() and p.suffix!='.safetensors' and sha(p)!=r['Sha256']:safe(p)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(download,files))
        except DownloadSpaceExhausted:
            for f in target.rglob('*.incomplete'):
                safe(f)
            skip()
    hashes={f['Path']:sha(target/f['Path']) for f in files}
    assert [hashes[k] for k in sorted(hashes) if k.endswith('.safetensors')]==expected
    for f in target.rglob('*.incomplete'):safe(f)
    for f in (X/'hf_cache').rglob('*'):
        if f.is_file() and ('blobs' in f.parts or f.name.endswith('.incomplete')) and not f.is_symlink():
            assert (X/'hf_cache').resolve() in f.resolve().parents
            if f.name.endswith('.incomplete') or sha(f) in hashes.values(): f.unlink()
    save(X/'model.json',dict(utc=utc(),repo=name,hf_revision=hfsha,origin='hf-mirror' if ok else 'ModelScope',file_revisions={r['Path']:hfsha if ok else r['Revision'] for r in files},sha256=hashes,weight_bytes=sum((target/n).stat().st_size for n in hashes if n.endswith('.safetensors'))))
    log('X′ 模型就绪 · '+utc()+' · '+name+' · '+str(rd(X/'model.json')['origin'])+' · 4 个权重分片 SHA-256 匹配，实际 revision 与来源见 xmodel/model.json。')
if __name__=='__main__':main()

