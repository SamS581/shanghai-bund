"""Read-only official Mapillary API probe for public Bund sequence.
Set MAPILLARY_CLIENT_TOKEN using a dedicated read-only app. The token is
never written, printed, or sent to resource URLs. The first run fetches
metadata availability only; downloads are opt-in and kept outside Git.
Inspect license terms for mesh/cluster derivatives before distribution.
Docs: https://mapillary.github.io/mapillary-python-sdk/docs/mapillary.config.api/mapillary.config.api.entities/
"""
import argparse,json,os,sys,time,hashlib
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlencode,urlparse
from urllib.error import HTTPError
p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--download',action='store_true');p.add_argument('--sequence',action='store_true');p.add_argument('--max-images',type=int,default=5);a=p.parse_args()
token=os.environ.get('MAPILLARY_CLIENT_TOKEN')
if not token:sys.exit('Set a read-only MAPILLARY_CLIENT_TOKEN in your environment. No requests made.')
a.output.mkdir(parents=True,exist_ok=True)
root='https://graph.mapillary.com/'
sequence='WS85oqDfABQcTmxRhGF0uv'
ids=['1888609395834269','1711232787134265','1631186428690159','1923943142310508','1619003929977744']
fields='id,geometry,computed_geometry,altitude,computed_altitude,computed_rotation,computed_compass_angle,camera_type,camera_parameters,atomic_scale,captured_at,width,height,sequence,mesh,sfm_cluster,thumb_original_url,thumb_2048_url'
def api(path,params):
 req=Request(root+path+'?'+urlencode(params),headers={'Authorization':'OAuth '+token,'Accept':'application/json'})
 try:
  with urlopen(req,timeout=30) as r:return json.load(r)
 except HTTPError as e:
  # Do not log tokens, response bodies or signed URLs.
  raise RuntimeError('Mapillary API HTTP '+str(e.code)) from None
def download(url,path):
 parsed=urlparse(url)
 if parsed.scheme!='https' or not (parsed.hostname and (parsed.hostname.endswith('.fbcdn.net') or parsed.hostname.endswith('.mapillary.com') or parsed.hostname.endswith('.facebook.com'))):raise ValueError('Unexpected external resource host; inspect before downloading.')
 # Never forward the app access token to an image or mesh resource.
 with urlopen(Request(url),timeout=60) as r,open(path,'wb') as f:
  size=0
  while True:
   b=r.read(1024*1024)
   if not b:break
   size+=len(b)
   if size>80*1024*1024:raise ValueError('Resource exceeds probe limit')
   f.write(b)
 return {'bytes':size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
def bounds(row):
 g=row.get('computed_geometry') or row.get('geometry') or {}
 coords=g.get('coordinates',[])
 return len(coords)==2 and 121.4840<coords[0]<121.4885 and 31.2365<coords[1]<31.2445
if a.sequence:
 data=api('image_ids',{'sequence_id':sequence})
 allids=[str(q['id']) for q in data.get('data',[]) if 'id'in q]
 if not allids:sys.exit('No sequence IDs returned.')
 print('Sequence image IDs returned:',len(allids))
 ids=allids
out=[];downloaded=0;clusters=set()
for id in ids:
 if downloaded>=a.max_images:break
 row=api(id,{'fields':fields});time.sleep(.25)
 if not bounds(row):continue
 # Store metadata without temporary signed URLs or credentials.
 stripped={k:v for k,v in row.items() if k not in ['thumb_original_url','thumb_2048_url','mesh','sfm_cluster']}
 stripped['resourceAvailability']={k:bool(row.get(k)) for k in ['thumb_original_url','thumb_2048_url','mesh','sfm_cluster']}
 stripped['sourceLink']='https://www.mapillary.com/app/?pKey='+id
 if a.download:
  url=row.get('thumb_original_url') or row.get('thumb_2048_url')
  if url:stripped['image']=download(url,a.output/(id+'.jpg'))
  mesh=row.get('mesh') or {};cluster=row.get('sfm_cluster') or {}
  if mesh.get('url'):stripped['meshDownload']=download(mesh['url'],a.output/(id+'.mesh'))
  if cluster.get('url') and cluster.get('id') not in clusters:
   stripped['clusterDownload']=download(cluster['url'],a.output/(str(cluster['id'])+'.cluster'));clusters.add(cluster.get('id'))
 downloaded+=1;out.append(stripped);print(id,stripped['resourceAvailability'],flush=True)
 (a.output/'manifest.json').write_text(json.dumps({'source':'Public Mapillary source sequence','sequence':sequence,'rows':out},indent=2)+'\n')
