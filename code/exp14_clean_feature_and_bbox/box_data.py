from stats_d import *
import requests,zipfile,io,collections,shutil
D=R/'bbox'
D.mkdir(exist_ok=True)
src='https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2014.zip'
if not (D/'boxes.json').is_file():
    path=D/'annotations_trainval2014.zip.incomplete'
    for a in range(4):
        try:
            with requests.get(src,stream=True,timeout=(20,90)) as r:
                r.raise_for_status()
                assert int(r.headers['content-length'])==252872794
                with path.open('wb') as f:
                    for b in r.iter_content(2**20):
                        if shutil.disk_usage(D).free<5e9: raise SystemExit(5)
                        f.write(b)
            sig=sha(path)
            with zipfile.ZipFile(path) as z:
                with z.open('annotations/instances_val2014.json') as f:
                    raw=json.load(f)
            break
        except Exception:
            if a==3:raise
            time.sleep(2*(a+1))
    ids={int(k['image'].rsplit('_',1)[1].split('.')[0]) for k in rd(P.parent/'data/exp7_pope/manifest.json')['adversarial']}
    assert len(ids)==300
    save(D/'boxes.json',dict(images={i['id']:i for i in raw['images'] if i['id'] in ids},
        boxes=[a for a in raw['annotations'] if a['image_id'] in ids],
        cat={a['name']:a['id'] for a in raw['categories']},source=src,source_sha=sig))
    path.unlink()
print('COCO box annotations ready',len(rd(D/'boxes.json')['images']))

