"""Acquire only selected official MIT-licensed Microsoft Rocketbox rigged
casual avatars and released seated motion clips. Keep source provenance,
verify exact sizes, no third-party cracked assets."""
import json,subprocess,concurrent.futures,hashlib,urllib.parse
from pathlib import Path
from PIL import Image
p=Path('quality-pilot-387/assets/rocketbox-769');tree=json.load(open('/tmp/rocketbox-tree.json'));rows=tree['tree'];names=['Female_Adult_04','Female_Adult_09','Male_Adult_04','Male_Adult_07']
paths=[]
for x in rows:
 f=x['path'];name=Path(f).name
 if x['type']!='blob':continue
 if any(f.startswith('Assets/Avatars/Adults/'+n+'/') for n in names):
  if name in [n+'.fbx' for n in names] or (name.lower().endswith('.tga') and any(s in name.lower() for s in ['body_color','head_color','body_normal','head_normal','opacity_color']) and 'wrinkle' not in name.lower() and ' - wr' not in name.lower()):paths.append(x)
 elif f.startswith('Assets/Animations/all_animations_max_motextr_static/') and name in ['f_sit_chair_idle_neutral_01.max.fbx','m_sit_chair_idle_neutral_01.max.fbx','f_sit_chair_idle_relaxed_01.max.fbx','m_sit_chair_idle_relaxed_01.max.fbx']:paths.append(x)
 elif f=='LICENSE.md':paths.append(x)
base='https://raw.githubusercontent.com/microsoft/Microsoft-Rocketbox/'+tree['sha']+'/'
def get(x):
 f=x['path'];dst=p/f;dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists() or dst.stat().st_size!=x['size']:
  subprocess.run(['curl','-fsSL','--retry','1','--max-time','120',base+urllib.parse.quote(f,safe='/'),'-o',str(dst)],check=True)
 assert dst.stat().st_size==x['size'],(f,dst.stat().st_size,x['size'])
 # Verify git blob SHA-1 exact bytes.
 b=dst.read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==x['sha']
 if dst.suffix.lower()=='.tga':
  im=Image.open(dst);im.save(dst.with_suffix('.png'),compress_level=3)
 return {'path':f,'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'gitBlobSha':x['sha']}
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as e:
 res=[]
 for f in concurrent.futures.as_completed([e.submit(get,x) for x in paths]):
  q=f.result();res.append(q);print(q['path'],q['bytes'],flush=True)
r={'source':'https://github.com/microsoft/Microsoft-Rocketbox','revision':tree['sha'],'license':'MIT','attribution':'Microsoft Rocketbox, Copyright (c) Microsoft, MIT License. See repository LICENSE.md.','assets':sorted(res,key=lambda q:q['path']),'limits':'Official rigged casual avatars, not scans of actual Shanghai visitors. Seated poses and placements are simulation.'};(p/'acquisition-770-public.json').write_text(json.dumps(r,indent=2));print('verified',len(res),flush=True)
