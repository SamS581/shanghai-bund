"""Cumulative private v0.321 update for exact verified v0.292 base.
Includes v0.307 daylight pavement material plus dusk-only tower replacement.
The alternate-light tower is not selected. All unchanged asset bytes verified."""
import json,hashlib,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
p=Path('release307');o=Path('pearl-overlay-321');qa=Path('pearl-browser-321');out=Path('release321-update');out.mkdir(exist_ok=True)
old=json.load(open(p/'exact-update-sha256.json'));assert len(old)==1183
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for k,h in old.items():assert sha(p/k)==h,k
# Real browser actual comparisons must have passed, including alternate
# exact framebuffer parity with previously selected build.
for tag in ['baseline-walk-1','dusk-walk-1','baseline-walk-2','dusk-walk-2','dusk-day-public-0','dusk-night-public-0']:
 r=json.load(open(qa/tag/'report.json'));assert len(r['results'])==1 and not r['errors'] and not r['network'],tag
for mode in ['day','night']:
 n=mode+'-public-0';a=Path('pearl-browser-319')/('baseline-'+n)/(n+'.png');b=qa/('dusk-'+n)/(n+'.png');assert np.array_equal(np.asarray(Image.open(a)),np.asarray(Image.open(b))),mode
m=json.load(open(o/'Full-scene/scene-manifest.json'));b=json.load(open(p/'Full-scene/scene-manifest.json'));assert m['lightingVariants']==b['lightingVariants'];assert m['pearlLandmark']['modes']==['dusk'];assert set(m['pearlLandmark']['projectionByVariant'])=={'dusk'};assert not m['pearlLandmark'].get('colorFiles')
t=next(x for x in m['splat']['tiles'] if x['id']=='shared-far');assert 'pearlModeMasks' not in t
# Verify only intended manifest changes.
orig=json.loads(json.dumps(m));orig['version']=b['version'];del orig['pearlLandmark'];tile=next(x for x in orig['splat']['tiles'] if x['id']=='shared-far');tile.pop('pearlDuskKeepMask');tile.pop('pearlDuskKeptPoints');assert orig==b
m['version']='0.321';m['pearlLandmark']['validation']='Three independent whole-photo dusk tower comparisons and two normal 75-degree walking views including 1.8m translation; day/night exact browser parity. Approximate structural geometry; real source colors; unobserved geometry/color inferred.'
manifest=json.dumps(m,separators=(',',':')).encode()
h=Path('pearl-browser-321/dusk-only/Bund-quality-viewer.html');assets={f'Full-scene/{f.name}':f for f in (o/'Full-scene').iterdir() if f.name!='scene-manifest.json'};assert len(assets)==34
new=dict(old);new['Full-scene/scene-manifest.json']=hashlib.sha256(manifest).hexdigest();new['Bund-quality-viewer.html']=sha(h)
for fn,f in assets.items():assert fn not in old;new[fn]=sha(f)
assert len(new)==1217
readme="""Shanghai Bund v0.321 cumulative update for v0.292
Extract into the SAME folder where v0.292 (or v0.307) is installed. Merge Full-scene and replace Bund-quality-viewer.html, scene-manifest.json, exact-update-sha256.json and README-UPDATE.txt. Open Bund-quality-viewer.html as before. You do not need v0.307 first.

Selected improvement: a calibrated coherent Oriental Pearl Tower in dusk, using the same stable 3D geometry across the route, 16 depth-tested photographic source views, and a precise localized replacement mask. Actual day/night appearance remains v0.307 exactly; the new alternate tower materials are not selected. Original source panoramas: Mapillary / andreymaznyak, CC BY-SA 4.0. Derivative dusk tower texture images are licensed CC BY-SA 4.0; the original captured route assets retain their original attributions. Unobserved geometry and color are explicitly inferred. This is still a reconstruction preview, not lifelike quality.
"""
zip_path=out/'Bund-v0.321-Cumulative-Update-for-v0.292.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 z.writestr('Full-scene/scene-manifest.json',manifest);z.write(h,'Bund-quality-viewer.html')
 for name,f in assets.items():z.write(f,name)
 z.writestr('exact-update-sha256.json',json.dumps(new,indent=2));z.writestr('README-UPDATE.txt',readme)
with zipfile.ZipFile(zip_path) as z:
 assert z.testzip() is None
 for name in ['Full-scene/scene-manifest.json','Bund-quality-viewer.html',*assets]:assert hashlib.sha256(z.read(name)).hexdigest()==new[name]
report={'version':'0.321','baseReferencedVerified':len(old),'newReferencedFiles':len(new),'newTowerAssets':len(assets),'changedReferencedFiles':len(assets)+2,'archiveBytes':zip_path.stat().st_size,'archiveSHA256':sha(zip_path),'actualDuskTowerMaskMean':{'baseline':.1023638399722377,'candidate':.07180723979874326},'actualWalkingViews':4,'dayNightByteIdentical':True,'limits':'Selected dusk coherent tower only; region surrounding tower mean slight regression, overall whole-frame near unchanged. Major remaining skyline and foreground holes. Day/night geometry unchanged.'}
(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
