"""Acquire ten publicly released, clothed, consented human scan meshes only.
No raw rig photos, demographic data or identity inference. HSRD-100 Digital
Reality Lab, CC BY 4.0 (commercial use and distribution with attribution).
Selected from preview poses for casual weather-appropriate anonymous entourage."""
import json,hashlib,subprocess,concurrent.futures,zipfile
from pathlib import Path
p=Path('quality-pilot-387/assets/hsrd-481');p.mkdir(parents=True,exist_ok=True)
base='https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/main/'
rows=[json.loads(x) for x in (p/'poses.jsonl').read_text().splitlines() if x.strip()]
ids=['HSR0015-Body-015','HSR0023-Body-054','HSR0027-Body-006','HSR0028-Body-052','HSR0040-Body-012','HSR0042-Body-018','HSR0081-Body-004','HSR0102-Body-019','HSR0112-Body-044','HSR0161-Body-006'];m={q['pose_id']:q for q in rows}
def run(id):
 r=m[id];fn=p/(id+'-LOD2.zip');url=base+r['files']['lod2'];subprocess.run(['curl','-fsSL','--retry','2','--max-time','180','-A','Mozilla/5.0',url,'-o',str(fn)],check=True);digest=hashlib.file_digest(open(fn,'rb'),'sha256').hexdigest();out=p/id;out.mkdir(exist_ok=True)
 with zipfile.ZipFile(fn) as f:
  items=[z for z in f.infolist() if Path(z.filename).suffix.lower() in ('.obj','.mtl','.jpg','.jpeg','.png') and not z.is_dir()]
  assert items and any(Path(z.filename).suffix.lower()=='.obj' for z in items); 
  for z in items:
   t=Path(z.filename);assert not t.is_absolute() and '..' not in t.parts
   target=out/t;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(f.read(z))
 return {'poseId':id,'sourceUrl':url,'zipSHA256':digest,'zipBytes':fn.stat().st_size,'heightM':float(r['height'])/100,'meshFiles':[str(z.relative_to(p)) for z in out.rglob('*') if z.is_file()]}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
 res=[]
 for f in concurrent.futures.as_completed([ex.submit(run,i) for i in ids]):
  x=f.result();res.append(x);print(x['poseId'],x['zipBytes'],flush=True)
rep={'source':'HSRD-100: 100 High-Quality 3D Human Scans Dataset, Digital Reality Lab, 2025','sourcePage':'https://huggingface.co/datasets/digitalrealitylab/HSRD-100','license':'CC BY 4.0','licenseLink':'https://creativecommons.org/licenses/by/4.0/','credit':'3D scans by Digital Reality Lab (www.digitalrealitylab.com), adapted from HSRD-100.','assets':sorted(res,key=lambda x:x['poseId']),'limits':'Real scanned models as anonymous synthetic visitor placements, not people identified in Shanghai source photos. Static poses only initially.'};(p/'acquisition-report.json').write_text(json.dumps(rep,indent=2));print('verified',len(res),'assets')
