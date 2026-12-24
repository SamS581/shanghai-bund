"""Acquire original privacy-blurred daytime/night candidate capture via official API.
No signed URL or token is stored in manifest. Only source image/pose records inside the target plaza.
"""
import argparse,json,os,hashlib,time,math
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlencode,urlparse
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
ROOT='https://graph.mapillary.com/'
FIELDS='id,geometry,computed_geometry,altitude,computed_altitude,computed_rotation,computed_compass_angle,camera_type,camera_parameters,atomic_scale,captured_at,width,height,sequence,thumb_original_url,thumb_2048_url,sfm_cluster'
SEQUENCES=[('day','WpXS19YlATB6JeGqiaHNFw'),('night','SluVBIxpcqG7my0hktbrDA')]
def call(path,params,token):
    req=Request(ROOT+path+'?'+urlencode(params),headers={'Authorization':'OAuth '+token,'Accept':'application/json'})
    for i in range(3):
        try:
            with urlopen(req,timeout=40) as r:return json.load(r)
        except HTTPError as e:
            if e.code not in (429,500,502,503,504) or i==2:raise RuntimeError('Mapillary HTTP '+str(e.code)) from None
            time.sleep(2**i)
def dl(url,path):
    host=urlparse(url).hostname or ''
    assert url.startswith('https://') and (host.endswith('.fbcdn.net') or host.endswith('.mapillary.com') or host.endswith('.facebook.com')), 'unexpected resource hostname'
    temp=path.with_suffix(path.suffix+'.partial')
    try:
        with urlopen(Request(url),timeout=75) as r,temp.open('wb') as f:
            total=0
            while True:
                buf=r.read(1024*1024)
                if not buf:break
                total+=len(buf)
                if total>80*1024*1024:raise ValueError('oversize')
                f.write(buf)
        temp.replace(path)
    finally:temp.unlink(missing_ok=True)
    return {'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
def acquire(out,token):
    out.mkdir(parents=True,exist_ok=True);result=[]
    for role,seq in SEQUENCES:
        folder=out/role;folder.mkdir(exist_ok=True);ids=call('image_ids',{'sequence_id':seq},token)['data']
        def worker(item):
            id=str(item['id'])
            try:
                r=call(id,{'fields':FIELDS},token);coord=(r.get('computed_geometry') or r.get('geometry') or {}).get('coordinates',[])
                if len(coord)!=2 or not (121.4840<coord[0]<121.4885 and 31.2365<coord[1]<31.2445):return None
                url=r.get('thumb_original_url') or r.get('thumb_2048_url')
                if not url:return None
                path=folder/(id+'.jpg');info=dl(url,path)
                with Image.open(path) as im:im.load();info['decodedDimensions']=list(im.size)
                info['originalResolution']=(info['decodedDimensions']==[r.get('width'),r.get('height')])
                cluster=r.get('sfm_cluster') or {}
                stripped={k:v for k,v in r.items() if k not in ['thumb_original_url','thumb_2048_url','sfm_cluster']}
                stripped.update({'sourceLink':'https://www.mapillary.com/app/?pKey='+id,'image':info,'clusterId':cluster.get('id')})
                return stripped,cluster.get('url')
            except Exception as e:
                print(role,id,'failed',type(e).__name__,flush=True);return None
        with ThreadPoolExecutor(max_workers=4) as ex:rows=[x for x in ex.map(worker,ids) if x]
        clusters={}
        for r,url in rows:
            if url and r['clusterId'] not in clusters:
                try:clusters[r['clusterId']]=dl(url,folder/(str(r['clusterId'])+'.cluster'))
                except Exception:pass
        items=[r for r,_ in rows];items.sort(key=lambda r:r['captured_at'])
        # Predeclare evenly spaced whole-image holdouts within each time-of-day.
        withheld={r['id'] for i,r in enumerate(items) if i%5==2}
        for r in items:r['role']='holdout' if r['id'] in withheld else 'train'
        report={'lighting':role,'sequence':seq,'sequenceCount':len(ids),'inAreaDownloaded':len(items),'originalResolution':sum(r['image']['originalResolution'] for r in items),'train':sum(r['role']=='train' for r in items),'holdout':len(withheld),'clusters':clusters,'rows':items}
        result.append(report);print({k:v for k,v in report.items() if k not in ['rows','clusters']},flush=True)
        (out/'manifest.json').write_text(json.dumps({'source':'Mapillary images CC BY-SA 4.0; provider poses; candidate sequences, not validated geometry','sequences':result},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();token=os.environ.get('MAPILLARY_CLIENT_TOKEN')
    if not token:raise SystemExit('Set MAPILLARY_CLIENT_TOKEN (read-only).')
    acquire(a.out,token)
