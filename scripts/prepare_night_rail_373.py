"""Exactly combine verified v372 near rail/pavement and already tested
CP366 night-only skyline/sky. Private photo assets remain user Library only.
All existing manifest fields are preserved except the known night additions."""
import json,os,shutil
from pathlib import Path
base=Path('release372');old=Path('night-combined-browser-366/candidate');out=Path('night-rail-browser-373');out.mkdir(exist_ok=True);candidate=out/'candidate';fs=candidate/'Full-scene';fs.mkdir(parents=True,exist_ok=True)
m=json.load(open(base/'Full-scene/scene-manifest.json'));n=json.load(open(old/'Full-scene/scene-manifest.json'));diff={k for k,v in n.items() if m.get(k)!=v};assert diff=={'version','splat','lightingVariants','upperLandmarks','railDetail','nightFacadeLandmarks'},diff
# Explicitly validate that splat and lighting differences are precisely night-only.
T=lambda x:next(t for t in x['splat']['tiles'] if t['id']=='shared-far');a=json.loads(json.dumps(n['splat']));b=json.loads(json.dumps(m['splat']));aT=next(t for t in a['tiles'] if t['id']=='shared-far');bT=next(t for t in b['tiles'] if t['id']=='shared-far');aT['pearlModeMasks'].pop('night');
if not aT['pearlModeMasks']:aT.pop('pearlModeMasks')
assert a==b
l=json.loads(json.dumps(n['lightingVariants']));l['night']['skyFile']=m['lightingVariants']['night']['skyFile'];assert l==m['lightingVariants'];assert [q['id'] for q in m['railDetail']['segments']]==['A','B','F']
for p in (base/'Full-scene').iterdir():
 if p.is_file() and not(fs/p.name).exists():os.link(p,fs/p.name)
for k in ['splat','lightingVariants','upperLandmarks','nightFacadeLandmarks']:m[k]=n[k]
m['version']='0.373-candidate';files=[];src=Path('night-upper-browser-357/candidate/Full-scene')
for p in src.iterdir():
 if p.name!='scene-manifest.json':files.append(p)
for p in Path('night-union-projection-364').iterdir():
 if p.suffix in ['.webp','.png','.bin']:files.append(p)
files.append(Path('night-sky-fit-365/night-sky-haze-365.png'));assert len(files)==32 and len(set(p.name for p in files))==32
for p in files:
 assert not (base/'Full-scene'/p.name).exists();shutil.copyfile(p,fs/p.name)
p=fs/'scene-manifest.json';tmp=fs/'manifest-new.tmp';tmp.write_text(json.dumps(m,separators=(',',':')));tmp.replace(p);shutil.copyfile(old/'Bund-quality-viewer.html',candidate/'Bund-quality-viewer.html')
# Frozen matched B poses from v372 selected six-view validation. Day/dusk
# must exactly preserve those pixels; night is intended improved.
q=json.load(open('selected-rail-browser-361/settled-cases-192.json'));cases=[x for x in q if x['label'] in ['extended-walk-B','selected-rail-day','selected-rail-night']];assert len(cases)==3;(out/'cases.json').write_text(json.dumps(cases,indent=2));report={'version':m['version'],'newAssets':len(files),'selectedRail':'A/B/F','nightOnlyChanges':True,'preservesV372NativePaving':True,'limits':'Night integrated candidate requires actual render/route checks and fixed day/dusk parity.'};(out/'setup-report.json').write_text(json.dumps(report,indent=2));print(report)
