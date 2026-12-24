"""Download only original calibrated spherical photos for selected planned tile(s).
Read-only official API; no token or signed resources saved. Frozen roles from plan.
"""
import argparse,json,os,hashlib
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from acquire_mapillary_lighting import call,dl
def main():
 p=argparse.ArgumentParser();p.add_argument('plan');p.add_argument('output',type=Path);p.add_argument('tiles',nargs='+');a=p.parse_args()
 token=os.environ.get('MAPILLARY_CLIENT_TOKEN');assert token,'Set MAPILLARY_CLIENT_TOKEN'
 plan=json.load(open(a.plan));selected=[t for t in plan['tiles'] if t['id'] in a.tiles];assert len(selected)==len(set(a.tiles))
 ids={}
 for t in selected:
  ids.update({v:'train' for v in t['trainIds']});ids.update({v:'holdout' for v in t['holdoutIds']})
 a.output.mkdir(exist_ok=True,parents=True)
 def worker(item):
  id,role=item;dst=a.output/(id+'.jpg')
  try:
   if dst.exists():
    try:
     with Image.open(dst) as im:im.load();assert im.size==(7680,3840)
    except (OSError,AssertionError):dst.unlink()
   if not dst.exists():
    r=call(id,{'fields':'id,thumb_original_url,width,height,camera_type,sequence,captured_at'},token)
    assert r['camera_type']=='spherical' and (r['width'],r['height'])==(7680,3840) and r.get('thumb_original_url')
    info=dl(r['thumb_original_url'],dst)
   else:info={'bytes':dst.stat().st_size,'sha256':hashlib.sha256(dst.read_bytes()).hexdigest()}
   with Image.open(dst) as im:im.load();assert im.size==(7680,3840)
   return {'id':id,'role':role,'sourceLink':'https://www.mapillary.com/app/?pKey='+id,**info}
  except Exception as e:print(id,'failed',type(e).__name__,flush=True);return None
 with ThreadPoolExecutor(max_workers=4) as ex:rows=[v for v in ex.map(worker,ids.items()) if v]
 report={'source':'andreymaznyak / Mapillary CC BY-SA 4.0, original privacy-blurred 7680x3840','tiles':a.tiles,'expected':len(ids),'verified':len(rows),'images':rows}
 (a.output/'manifest.json').write_text(json.dumps(report,indent=2));print('verified',len(rows),'of',len(ids),flush=True);assert len(rows)==len(ids)
if __name__=='__main__':main()
