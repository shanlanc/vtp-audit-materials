from stats_d import *
import random,collections,concurrent.futures,shutil,io
from PIL import Image
import requests
root=P.parent
x=R/'xmodel'
d=x/'pilot_images'
d.mkdir(exist_ok=True)
q=collections.defaultdict(list)
for s in (root/'data/exp7_pope/coco_pope_adversarial.json').read_text().splitlines():
    if s.strip():
        r=json.loads(s);q[r['image']].append(r)
formal={r['image'] for r in rd(root/'data/exp7_pope/manifest.json')['adversarial']}
candidates=sorted(set(q)-formal)
assert len(candidates)==200
names=random.Random(20261214).sample(candidates,20)
assert not set(names)&formal
save(x/'pilot_ids.json',dict(seed=20261214,order='random.Random.sample from sorted eligible official ids',names=names))
def fetch(name):
    p=d/name
    url='https://s3.amazonaws.com/images.cocodataset.org/val2014/'+name
    if not p.is_file():
        for i in range(5):
            try:
                if shutil.disk_usage(x).free<5e9: raise SystemExit(5)
                a=requests.get(url,timeout=(10,45));a.raise_for_status()
                raw=a.content
                with Image.open(io.BytesIO(raw)) as im:im.verify()
                p.write_bytes(raw)
                break
            except Exception as e:
                print(name,type(e))
                if i==4:raise
    assert len(q[name])==6
    return dict(image=name,path=str(p),questions=q[name],sha256=sha(p),source=url)
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    data=list(pool.map(fetch,names))
save(x/'pilot.json',data)
print('test input only',len(data),sum(len(r['questions']) for r in data))

