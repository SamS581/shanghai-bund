"""Acquire the four already used licensed HSRD-100 walking templates at
higher LOD1. Only public released textured meshes, no rig photographs."""
import json,hashlib,subprocess,concurrent.futures,zipfile
from pathlib import Path
p=Path('quality-pilot-387/assets/hsrd-507-lod1');p.mkdir(exist_ok=True)
old=json.load(open('quality-pilot-387/assets/hsrd-481/acquisition-report.json'))
ids=['HSR0015-Body-015','HSR0081-Body-004','HSR0112-Body-044','HSR0161-Body-006']
def run(r):
 id=r['poseId'];url=r['sourceUrl'].replace('Scan-LOD2.zip','Scan-LOD1.zip');f=p/(id+'.zip')
 subprocess.run(['curl','-fsSL','--retry','1','--max-time','160',url,'-o',str(f)],check=True)
 out=p/id;out.mkdir(exist_ok=True)
 with zipfile.ZipFile(f) as z:
  items=[i for i in z.infolist() if not i.is_dir() and Path(i.filename).suffix.lower() in ('.obj','.mtl','.png','.jpg','.jpeg')];assert any(Path(i.filename).suffix.lower()=='.obj' for i in items)
  for i in items:
   q=Path(i.filename);assert not q.is_absolute() and '..' not in q.parts
   (out/q.name).write_bytes(z.read(i))
 digest=hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
 return {'poseId':id,'sourceUrl':url,'sha256':digest,'bytes':f.stat().st_size,'meshFiles':[x.name for x in out.iterdir()]}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
 rows=[]
 for t in concurrent.futures.as_completed([ex.submit(run,r) for r in old['assets'] if r['poseId'] in ids]):
  try:r=t.result();rows.append(r);print(r,flush=True)
  except Exception as e:print('FAILED',str(e),flush=True)
rep={'source':'Digital Reality Lab HSRD-100, CC BY 4.0','credit':old['credit'],'assets':rows,'limits':'Existing anonymous simulated visitor placements. Static scan, no identity inference.'}
(p/'report.json').write_text(json.dumps(rep,indent=2))
