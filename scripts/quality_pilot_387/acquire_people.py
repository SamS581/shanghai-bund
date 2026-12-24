"""Restore previously licensed native-resolution synthetic people, not real visitors."""
import subprocess,hashlib,json,re
from pathlib import Path
out=Path('quality-pilot-387/assets/people');out.mkdir(parents=True,exist_ok=True)
docs=Path('bund-progress/docs/ASSETS.md').read_text()
rows=[]
for name,url,h in re.findall(r'\x60([a-z-]+\.glb)\x60: \[GLB\]\((https://cdn\.mint\.gg/owned-artifacts/[^)]+)\), SHA256 ([0-9a-f]{64})',docs):
 p=out/name
 subprocess.run(['curl','-L','--retry','2','--max-time','60','-fsS',url,'-o',str(p)],check=True)
 actual=hashlib.file_digest(open(p,'rb'),'sha256').hexdigest();assert actual==h,(name,actual,h)
 rows.append({'file':name,'url':url,'sha256':actual,'bytes':p.stat().st_size,'license':'CC0 synthetic model (source previously verified in project)'})
assert len(rows)==4;print(rows);(out/'manifest.json').write_text(json.dumps(rows,indent=2))
