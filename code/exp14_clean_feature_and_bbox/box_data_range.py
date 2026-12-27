"""Read only the COCO val2014 boxes archive member using HTTPS ranges."""
from stats_d import *
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import io,requests,re,struct,zipfile,zlib,binascii,shutil
D=R/'bbox'
URL='https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2014.zip'
LENGTH=252872794
MEMBER='annotations/instances_val2014.json'
def span(a,b):
    for k in range(7):
        try:
            if shutil.disk_usage(D).free<5_000_000_000:raise SystemExit(5)
            with requests.get(URL,params={'exp14_range':f'{a}-{b}'},headers={'Range':f'bytes={a}-{b}'},timeout=(15,120),stream=True) as r:
                assert r.status_code==206 and r.headers['Content-Range']==f'bytes {a}-{b}/{LENGTH}',(r.status_code,r.headers.get('Content-Range'))
                data=r.content
                assert len(data)==b-a+1
                return data
        except Exception:
            if k==6:raise
            time.sleep(3*(k+1))
def main():
    tail=span(LENGTH-65557,LENGTH-1)
    i=tail.rfind(b'PK\x05\x06')
    assert i>=0
    ds,offset=struct.unpack_from('<2I',tail,i+12)
    central=span(offset,offset+ds-1)
    fake=central+tail[i:]
    with zipfile.ZipFile(io.BytesIO(fake)) as z:
        c=z.getinfo(MEMBER)
        # ZipFile translates the archive offset when the leading members are absent.
        real_offset=c.header_offset+offset
        header=span(real_offset,real_offset+29)
        assert header[:4]==b'PK\x03\x04'
        nm,xlen=struct.unpack_from('<2H',header,26)
        start=real_offset+30+nm+xlen
        assert c.compress_type==zipfile.ZIP_DEFLATED
        n=c.compress_size
        crc=c.CRC
    width=1*2**20
    bounds=[(j,min(start+n-1,j+width-1)) for j in range(start,start+n,width)]
    print(MEMBER,'compressed bytes',n,'requests',len(bounds),flush=True)
    with ThreadPoolExecutor(12) as pool:
        compressed=b''.join(pool.map(lambda t: span(*t),bounds))
    raw=zlib.decompress(compressed,-15)
    assert binascii.crc32(raw)==crc and len(raw)==c.file_size
    p=json.loads(raw)
    ids={int(v['image'].rsplit('_',1)[1].split('.')[0]) for v in rd(P.parent/'data/exp7_pope/manifest.json')['adversarial']}
    im={i['id']:i for i in p['images'] if i['id'] in ids}
    assert len(im)==len(ids)==300
    out=dict(images=im,boxes=[a for a in p['annotations'] if a['image_id'] in ids],
        cat={a['name']:a['id'] for a in p['categories']},source=URL,member=MEMBER,
        member_sha=hashlib.sha256(raw).hexdigest(),member_zip_crc32=f'{crc:08x}')
    save(D/'boxes.json',out)
    print(len(im),'images',len(out['boxes']),'boxes')
if __name__=='__main__':main()

