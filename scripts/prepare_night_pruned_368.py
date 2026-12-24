"""Optional night sky-center rejection candidate, preserving upper correction
and all prior combined night assets. No day/dusk or near field changes."""
from pathlib import Path
import shutil,os,json,numpy as np
base=Path('night-combined-browser-366/candidate');out=Path('night-pruned-browser-368');out.mkdir(exist_ok=True);cand=out/'candidate';
if not cand.exists():shutil.copytree(base,cand,copy_function=os.link)
fs=cand/'Full-scene';m=json.load(open(fs/'scene-manifest.json'));r=json.load(open('night-sky-prune-368/report.json'));t=next(x for x in m['splat']['tiles'] if x['id']=='shared-far');v=t['pearlModeMasks']['night'];assert v['kept']==r['priorKept'];name='night-sky-prune-368.bin';shutil.copyfile(Path('night-sky-prune-368')/name,fs/name);v['file']=name;v['kept']=r['kept'];m['version']='0.368-candidate';tmp=fs/'manifest.tmp';tmp.write_text(json.dumps(m,separators=(',',':')));tmp.replace(fs/'scene-manifest.json');print('night-only further removed',r['additionalRemoved'])
