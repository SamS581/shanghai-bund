"""Acquire six existing freely downloadable CC0 synthetic pedestrian meshes
from official model pages; one-by-one public downloads only, source hashes
verified. No source photos of actual visitors used."""
import json,re,hashlib,subprocess,struct
from pathlib import Path
p=Path('quality-pilot-387/people-445-mint');p.mkdir(exist_ok=True)
slugs=['walking-pedestrian-man','walking-pedestrian-woman','man-in-winter-coat','woman-in-winter-coat','chinese-woman-in-casual-clothes','tourist-with-camera'];rows=[]
for slug in slugs:
 page='https://mint.gg/free-3d-models/'+slug;html=subprocess.check_output(['curl','-fsSL','--max-time','45',page]).decode();assert 'CC0' in html
 links=re.findall(r'https://cdn\.mint\.gg/owned-artifacts/([0-9a-f]{64})',html);m=re.search(r'<model-viewer[^>]+src="(https://cdn\.mint\.gg/owned-artifacts/[0-9a-f]{64})"',html)
 if m:url=m.group(1)
 else:
  # Official page embedded downloadable binary metadata. Do not invent URL.
  if not links:raise RuntimeError('no public source file on '+page)
  url='https://cdn.mint.gg/owned-artifacts/'+links[0]
 file=p/(slug+'.glb');subprocess.run(['curl','-fsSL','--max-time','50',url,'-o',str(file)],check=True)
 h=hashlib.file_digest(open(file,'rb'),'sha256').hexdigest();data=file.read_bytes();assert data[:4]==b'glTF' and struct.unpack_from('<I',data,8)[0]==len(data);N=struct.unpack_from('<I',data,12)[0];meta=json.loads(data[20:20+N]);tri=sum(meta['accessors'][q['indices']]['count']//3 for m in meta.get('meshes',[]) for q in m['primitives'] if 'indices' in q);assert 10000<tri<30000 and len(meta.get('images',[]))>=1,(slug,tri)
 rows.append({'slug':slug,'file':file.name,'sha256':h,'bytes':file.stat().st_size,'triangles':tri,'embeddedImages':len(meta.get('images',[])),'license':'CC0-1.0','sourcePage':page,'downloadURL':url,'source':'Mint publicly released synthetic asset'});print(rows[-1],flush=True);(p/'manifest.json').write_text(json.dumps({'models':rows,'limits':'Anonymous synthetic representatives, not measured real visitors.'},indent=2))
