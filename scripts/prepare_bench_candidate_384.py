import os,json,shutil
from pathlib import Path
base=Path('release382');out=Path('bench-browser-384/candidate');fs=out/'Full-scene';fs.mkdir(parents=True,exist_ok=True)
for p in (base/'Full-scene').iterdir():
 if p.is_file() and not(fs/p.name).exists():os.link(p,fs/p.name)
shutil.copyfile('bund-progress/dist-quality/Bund-quality-viewer.html',out/'Bund-quality-viewer.html')
r=json.load(open('bench-fit-384/report.json'));m=json.load(open(base/'Full-scene/scene-manifest.json'))
m['benchDetail']={'corners':r['candidateCorners'],'topFile':'bench-west-top-384.webp','frontFile':'bench-west-front-384.webp','modes':['dusk'],'source':'Five Mapillary training camera measurements, andreymaznyak CC BY-SA 4.0','limits':'Top/front actual single training photograph; ends/back estimated; no heldout image used for texture.'}
tmp=fs/'manifest.tmp';tmp.write_text(json.dumps(m,separators=(',',':')));tmp.replace(fs/'scene-manifest.json')
for p in Path('bench-texture-384').glob('*.webp'):shutil.copyfile(p,fs/p.name)
