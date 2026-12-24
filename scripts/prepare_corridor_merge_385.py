"""Independent qualifying pavement additions to v0.382, dusk only."""
import json,sys,os,shutil
from pathlib import Path
base=Path('release382');out=Path('corridor-merge-385');fs=out/'candidate/Full-scene';fs.mkdir(exist_ok=True,parents=True)
tiles=sys.argv[1:] or ['tile-09'];m=json.load(open(base/'Full-scene/scene-manifest.json'));spec=m['nativePavingDetail'];assert isinstance(spec,list) and len(spec)==4
for p in (base/'Full-scene').iterdir():
 if p.is_file() and not(fs/p.name).exists():os.link(p,fs/p.name)
shutil.copyfile(base/'Bund-quality-viewer.html',out/'candidate/Bund-quality-viewer.html')
cases=[]
for tile in tiles:
 src=Path('corridor-paving-376-'+tile);source=json.load(open(src/'report.json'));browser=Path('corridor-browser-378-'+tile);qa=json.load(open(browser/'actual-report.json'))
 assert qa['allFixedImproved'] and qa['allWholeImproved']
 assert not any(q['tile']==tile for q in spec)
 asset=f'corridor-15mm-{tile}-378.png';spec.append({'tile':tile,'file':asset,'boundsXZ':source['boundsXZ'],'dimensions':source['dimensions'],'texelM':source['texelM'],'observedAreaM2':source['observedAreaM2'],'source':f'{source["trainViews"]} original training photos; 2+ corroborated, no holdouts; dusk only'})
 shutil.copyfile(src/'paving-15mm-consensus.png',fs/asset)
 cs=json.load(open(src/'cases.json'));cases.append(cs[0])
m['version']='0.385-candidate';tmp=fs/'manifest.tmp';tmp.write_text(json.dumps(m,separators=(',',':')));tmp.replace(fs/'scene-manifest.json')
q=cases[0]
parity=[dict(q,mode=x,label='tile-09-parity-'+x) for x in ['day','night']]
(out/'base-cases.json').write_text(json.dumps(parity,indent=2))
(out/'cases.json').write_text(json.dumps(cases+parity,indent=2));print(tiles)
