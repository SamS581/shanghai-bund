"""Download official CC0 asset files from Poly Haven, verify published MD5 and lengths."""
from pathlib import Path
import json,hashlib,subprocess,concurrent.futures
base=Path('quality-pilot-387/assets');results=[]
def fetch(t):
 p,s=t;p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists() or p.stat().st_size!=s['size']:
  subprocess.run(['curl','-L','--retry','2','--max-time','120','-fsS',s['url'],'-o',str(p)],check=True)
 h=hashlib.file_digest(open(p,'rb'),'md5').hexdigest();assert h==s['md5'] and p.stat().st_size==s['size'],str(p)
 return {'path':str(p.relative_to(base)),'bytes':s['size'],'md5':h,'source':s['url']}
jobs=[]
for n in ['tree_small_02','shrub_04']:
 d=json.load(open(base/(n+'-api.json')))['gltf']['1k']['gltf'];root=base/n;name=d['url'].split('/')[-1];jobs.append((root/name,d));jobs += [(root/k,v) for k,v in d['include'].items()]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool: results=list(pool.map(fetch,jobs))
(base/'verified-manifest.json').write_text(json.dumps({'license':'CC0 Poly Haven, Rico Cilliers; replacement vegetation assets are analogs, not scans of Shanghai specimens','sources':results},indent=2));print('verified',len(results),sum(v['bytes'] for v in results))
