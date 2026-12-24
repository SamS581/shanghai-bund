"""Night-only extra sky centre pruning on selected v374. Previous CP368
actual heldout comparisons already pass; test matched integrated B night.
Day/dusk unchanged by manifest construction, exact same standalone viewer."""
import json,os,shutil
from pathlib import Path
base=Path('release374');out=Path('night-pruned-rail-377');out.mkdir(exist_ok=True);fs=out/'candidate/Full-scene';fs.mkdir(parents=True,exist_ok=True);m=json.load(open(base/'Full-scene/scene-manifest.json'));old=json.loads(json.dumps(m));mask=Path('night-sky-prune-368/night-sky-prune-368.bin');rec=json.load(open('night-sky-prune-368/report.json'));t=next(x for x in m['splat']['tiles'] if x['id']=='shared-far');p=t['pearlModeMasks']['night'];assert p['kept']==rec['priorKept'];p['file']=mask.name;p['kept']=rec['kept'];m['version']='0.377-candidate'
for f in (base/'Full-scene').iterdir():
 if f.is_file() and not (fs/f.name).exists():os.link(f,fs/f.name)
shutil.copyfile(mask,fs/mask.name);tmp=fs/'manifest.tmp';tmp.write_text(json.dumps(m,separators=(',',':')));tmp.replace(fs/'scene-manifest.json');shutil.copyfile(base/'Bund-quality-viewer.html',out/'candidate/Bund-quality-viewer.html');q=json.load(open('night-rail-browser-373/cases.json'));(out/'cases.json').write_text(json.dumps([x for x in q if x['mode']=='night'],indent=2));print('pruned integrated candidate')
