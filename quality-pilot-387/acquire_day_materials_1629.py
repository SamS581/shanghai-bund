"""Acquire small official CC0 Poly Haven physical material and sky
assets. Generic comparable material/sky, not claimed actual Shanghai
photography. Verify API-specified bytes and MD5, record SHA256."""
from pathlib import Path
import urllib.request,json,hashlib
D=Path(__file__).resolve().parent/'journey-expansion-1493'/'external-day-assets-1629';D.mkdir(exist_ok=True)
ua={'User-Agent':'Shanghai 3D reconstruction research/1.0 (individual project; source attribution Poly Haven)'}
def get(url):
 with urllib.request.urlopen(urllib.request.Request(url,headers=ua),timeout=40)as f:return f.read()
def api(kind,a):return json.loads(get('https://api.polyhaven.com/'+kind+'/'+a))
selected={'mud_road_puresky':[('hdri','2k','hdr')],'clean_asphalt':[('Diffuse','2k','jpg'),('nor_gl','2k','jpg'),('Rough','2k','jpg')],'granite_tile_04':[('Diffuse','2k','jpg'),('nor_gl','2k','jpg'),('Rough','2k','jpg')]}
r=[]
for a,items in selected.items():
 try:d=api('files',a);info=api('info',a)
 except Exception as e:print('API failed',a,str(e)[:160]);continue
 for k,sz,ext in items:
  try:
   e=d[k][sz][ext];dest=D/(a+'_'+k+'_'+sz+'.'+ext);data=dest.read_bytes()if dest.exists()else get(e['url'])
   assert len(data)==e['size'] and hashlib.md5(data).hexdigest()==e['md5'];dest.write_bytes(data)
   z={'asset':a,'map':k,'resolution':sz,'filename':dest.name,'sourcePage':'https://polyhaven.com/a/'+a,'originalURL':e['url'],'license':'CC0','licenseURL':'https://polyhaven.com/en/license','authors':info.get('authors'),'dimensions':info.get('dimensions'),'apiBytes':e['size'],'md5':e['md5'],'sha256':hashlib.sha256(data).hexdigest()};r.append(z);print(z,flush=True)
  except Exception as e:print('download failed',a,k,str(e)[:150],flush=True)
(D/'official-assets-public.json').write_text(json.dumps({'assets':r,'limits':'Generic sky/material scans from Poly Haven CC0, not exact Shanghai source materials. Material scale based on source scan dimension where provided. Only selected visual candidates use them; no unrelated source embedded.'},indent=2))
