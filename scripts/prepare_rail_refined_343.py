"""Second experimental local rail candidate. Prior QA shows correct
geometry but greater fixed rail-pixel error. Correct lamp positions,
add observed bin face, smooth thin wires, clip pavement/water seams."""
from pathlib import Path
import json,os,shutil
base=Path('rail-browser-338/candidate');out=Path('rail-browser-343/candidate');fs=out/'Full-scene';fs.mkdir(parents=True,exist_ok=True)
for p in (base/'Full-scene').iterdir():
 if p.is_file() and not (fs/p.name).exists():os.link(p,fs/p.name)
shutil.copyfile('bund-progress/dist-quality/Bund-quality-viewer.html',out/'Bund-quality-viewer.html')
m=json.load(open(fs/'scene-manifest.json'));q=json.load(open('rail-refine-343/report.json'));m['version']='0.343-candidate';d=m['railDetail'];d['version']=2;d['piers']=[{k:v for k,v in x.items() if k in ['id','frontCenterXZ','tangentAngleRad','widthM','heightM','depthM','mountWorldM','shadeAnchorZ','shadeWorldM']} for x in q['piers']];d['bin']=q['bin'];d['limits']+=' Actual shade centers corrected above measured piers; bin front two-view triangulation, lid inferred; analytic world-unit wires; pavement and water follow local measured edge.'
(fs/'scene-manifest.json').unlink();(fs/'scene-manifest.json').write_text(json.dumps(m,separators=(',',':')));shutil.copyfile('rail-refine-343/rail-bin-front-343.webp',fs/'rail-bin-front-343.webp')
print('candidate files',len(list(fs.iterdir())))
