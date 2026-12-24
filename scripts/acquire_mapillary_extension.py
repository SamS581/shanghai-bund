"""Retrieve a contiguous selected window from the verified Mapillary route.
Token is supplied in process environment, never written or logged. Source
photographs and provider resources remain in the non-repository cache.
"""
import argparse,concurrent.futures,hashlib,json,os,time
from pathlib import Path
from urllib.error import HTTPError
from acquire_mapillary_route import api,get_file,valid_image,FIELDS
def main():
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);p.add_argument('route',type=Path);p.add_argument('--min-z',type=float,required=True);p.add_argument('--max-z',type=float,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    tok=os.environ.get('MAPILLARY_CLIENT_TOKEN')
    if not tok:raise SystemExit('Token required via process environment')
    rows=[r for r in json.load(open(a.route))['images'] if a.min_z<=r['xzM'][1]<=a.max_z]
    a.cache.mkdir(exist_ok=True,parents=True);print('Selected',len(rows),flush=True)
    def fetch(r):
        id=r['id'];jpg=a.cache/(id+'.jpg');meta=a.cache/(id+'.json')
        if valid_image(jpg) and meta.exists():return {'id':id,'status':'cached'}
        for i in range(3):
            try:
                q=api(id,{'fields':FIELDS},tok)
                get_file(q['thumb_original_url'],jpg)
                if not valid_image(jpg):raise ValueError('Invalid original')
                clean={k:v for k,v in q.items() if k not in {'mesh','sfm_cluster','thumb_original_url'}}
                clean['resourceAvailability']={k:bool(q.get(k)) for k in ('mesh','sfm_cluster','thumb_original_url')}
                clean['sourceLink']='https://www.mapillary.com/app/?pKey='+id
                clean['image']={'bytes':jpg.stat().st_size,'sha256':hashlib.sha256(jpg.read_bytes()).hexdigest()}
                meta.write_text(json.dumps(clean,indent=2)+'\n');return {'id':id,'status':'verified','bytes':jpg.stat().st_size,'sha256':clean['image']['sha256']}
            except Exception as e:
                why=type(e).__name__+(' '+str(e.code) if isinstance(e,HTTPError) else '')
                if isinstance(e,HTTPError) and e.code in (401,403,429):break
                time.sleep(1+i)
        return {'id':id,'status':why}
    result=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1,min(a.workers,4))) as ex:
        for v in ex.map(fetch,rows):print(v['id'],v['status'],flush=True);result.append(v)
    report={'rangeZ':[a.min_z,a.max_z],'rows':result,'verified':sum(v['status'] in ('cached','verified') for v in result)}
    (a.cache/'extension-acquisition.json').write_text(json.dumps(report,indent=2)+'\n');print('Verified',report['verified'],'of',len(rows),flush=True)
if __name__=='__main__':main()
