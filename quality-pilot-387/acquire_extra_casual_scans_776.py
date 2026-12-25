"""Acquire six additional clothed HSRD-100 CC BY 4.0 scan poses from
official original LOD2 mesh downloads. Selected by posture/clothing only;
no source photos, identity records or demographic data. Intended for
anonymous optional crowd diversity."""
import json,hashlib,subprocess,concurrent.futures,zipfile,shutil
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/assets/hsrd-767');d=p/'extra-776';d.mkdir(exist_ok=True);rows={q['pose_id']:q for q in json.load(open(p/'pose-files-private.json'))};names=['HSR0015-Body-009','HSR0028-Body-010','HSR0040-Body-023','HSR0042-Body-007','HSR0112-Body-007','HSR0161-Body-012'];base='https://huggingface.co/datasets/digitalrealitylab/HSRD-100/resolve/main/'
def get(id):
 q=rows[id];path=q['files']['lod2'];url=base+path;z=d/(id+'.zip')
 if not z.exists():subprocess.run(['curl','-fsSL','--retry','1','--max-time','180','-A','Mozilla/5.0',url,'-o',str(z)],check=True)
 sha=hashlib.file_digest(z.open('rb'),'sha256').hexdigest();t=d/id;t.mkdir(exist_ok=True)
 with zipfile.ZipFile(z) as f:
  assert f.testzip() is None
  for o in f.infolist():
   if not o.is_dir() and Path(o.filename).suffix.lower() in ['.obj','.mtl','.jpg','.jpeg','.png']:
    q=Path(o.filename);assert not q.is_absolute() and '..' not in q.parts
    dst=t/q.name;dst.write_bytes(f.read(o))
 obj=list(t.glob('*.obj'));assert len(obj)==1
 imgs=[f for f in t.iterdir() if f.suffix.lower() in ['.jpg','.jpeg','.png']];diffuse=[f for f in imgs if "diffuse" in f.name.lower() or "albedo" in f.name.lower() or "color" in f.name.lower()];tex=max(diffuse or imgs,key=lambda f:f.stat().st_size);im=Image.open(tex).convert('RGB');im.thumbnail((2048,2048));im.save(t/'diffuse-preview2k.jpg',quality=94)
 return {'poseId':id,'sourceUrl':url,'zipSHA256':sha,'zipBytes':z.stat().st_size,'obj':obj[0].name,'previewTexture':'diffuse-preview2k.jpg'}
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
 out=[]
 for f in concurrent.futures.as_completed([ex.submit(get,n) for n in names]):
  q=f.result();out.append(q);print(q['poseId'],q['zipBytes'],flush=True)
r={'sourcePage':'https://huggingface.co/datasets/digitalrealitylab/HSRD-100','license':'CC BY 4.0','credit':'3D scans by Digital Reality Lab (www.digitalrealitylab.com), adapted from HSRD-100.','assets':sorted(out,key=lambda q:q['poseId']),'limits':'Licensed scan meshes, selected by clothing/standing poses; no identification or relation to actual Shanghai people.'};(d/'acquisition-776-public.json').write_text(json.dumps(r,indent=2));print('verified',len(out),flush=True)
