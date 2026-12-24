"""Cumulative upper tower candidate, gated on actual fully sorted WebGL QA."""
import json,hashlib,zipfile,sys
from pathlib import Path
import numpy as np
from PIL import Image
version=sys.argv[1] if len(sys.argv)>1 else '0.334'
p=Path('release321');o=Path('upper-overlay-328');qa=Path('upper-browser-328');out=Path('release-upper-update');out.mkdir(exist_ok=True)
old=json.load(open(p/'exact-update-sha256.json'));assert len(old)==1217
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for k,h in old.items():assert sha(p/k)==h,k
for name in ('upper-5','upper-25','upper-walk','day-walk-1','night-walk-1'):
 for tag in ('baseline','candidate'):
  f=qa/(tag+'-'+name)/'report.json';r=json.load(open(f));assert len(r['results'])==1 and not r['errors'] and not r['network'],f
  s=r['results'][0]['sort'];assert s['active']>0 and not s['sorting'] and not s['dirty'] and s['displayVersion']==s['currentVersion'],s
for mode in ('day','night'):
 n=mode+'-walk-1';a=qa/('baseline-'+n)/(n+'.png');b=qa/('candidate-'+n)/(n+'.png');assert np.array_equal(np.asarray(Image.open(a)),np.asarray(Image.open(b))),mode
metrics=[]
for n in ('upper-5','upper-25'):
 ref=np.array(Image.open('upper-qa-328/'+n+'-ref.png').convert('RGB'),dtype=float)/255
 mask=np.array(Image.open('upper-qa-328/'+n+'-mask.png'))>0
 region=np.array(Image.open('upper-qa-328/'+n+'-region.png'))>0
 d=[]
 for tag in ('baseline','candidate'):
  rgb=np.array(Image.open(qa/(tag+'-'+n)/(n+'.png')).convert('RGB'),dtype=float)/255;e=abs(rgb-ref)
  d.append([float(e[mask].mean()),float(e[region].mean()),float(e.mean())])
 assert all(y<=x for x,y in zip(*d)),d
 metrics.append({'name':n,'fixedPixels':int(mask.sum()),'baseline':d[0],'candidate':d[1]})
m=json.load(open(o/'Full-scene/scene-manifest.json'));b=json.load(open(p/'Full-scene/scene-manifest.json'));assert m['lightingVariants']==b['lightingVariants'] and m['upperLandmarks']['modes']==['dusk']
orig=json.loads(json.dumps(m));orig['version']=b['version'];orig.pop('upperLandmarks')
t=next(x for x in orig['splat']['tiles'] if x['id']=='shared-far');bt=next(x for x in b['splat']['tiles'] if x['id']=='shared-far')
for k in ('pearlDuskKeepMask','pearlDuskKeptPoints'):t[k]=bt[k]
assert orig==b
m['version']=version;m['upperLandmarks']['validation']='Two wholly withheld calibrated perspectives and one translated normal-eye view verified with explicitly settled Gaussian sorting; day/night exactly unchanged. Approximate coherent upper geometry and training-only photographic projection.'
manifest=json.dumps(m,separators=(',',':')).encode()
h=qa/'candidate/Bund-quality-viewer.html'
assets={f'Full-scene/{f.name}':f for f in (o/'Full-scene').iterdir() if f.name!='scene-manifest.json'};assert len(assets)==38
# Include previous cumulative update assets to permit direct application to v292.
basezip=Path('release321-update/Bund-v0.321-Cumulative-Update-for-v0.292.zip')
with zipfile.ZipFile(basezip) as z:
 earlier=[n for n in z.namelist() if n.startswith('Full-scene/') and n!='Full-scene/scene-manifest.json']
 assert len(earlier)==34
 for n in earlier:assert hashlib.sha256(z.read(n)).hexdigest()==old[n]
new=dict(old);new['Full-scene/scene-manifest.json']=hashlib.sha256(manifest).hexdigest();new['Bund-quality-viewer.html']=sha(h)
for fn,f in assets.items():assert fn not in old;new[fn]=sha(f)
assert len(new)==1255
readme=f"""Shanghai Bund v{version} cumulative update for v0.292
Extract into the SAME folder containing your v0.292 (or v0.321) installation. Merge Full-scene and replace Bund-quality-viewer.html, scene-manifest.json, exact-update-sha256.json and README-UPDATE.txt. Open Bund-quality-viewer.html as before.
Selected dusk improvements: coherent Oriental Pearl and higher portions of Shanghai Tower, SWFC and Jin Mao. Actual source photos on approximately reconstructed geometry. Day/night are unchanged; hidden lower architecture and foreground remain incomplete. Source panoramas: Mapillary / andreymaznyak, CC BY-SA 4.0. Derivative texture images CC BY-SA 4.0; other route assets retain original attributions. This remains a reconstruction preview, not a lifelike scene.
"""
zp=out/f'Bund-v{version}-Cumulative-Update-for-v0.292.zip'
with zipfile.ZipFile(basezip) as bzip, zipfile.ZipFile(zp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 z.writestr('Full-scene/scene-manifest.json',manifest);z.write(h,'Bund-quality-viewer.html')
 for n in earlier:z.writestr(n,bzip.read(n))
 for n,f in assets.items():z.write(f,n)
 z.writestr('exact-update-sha256.json',json.dumps(new,indent=2));z.writestr('README-UPDATE.txt',readme)
with zipfile.ZipFile(zp) as z:
 assert z.testzip() is None
 for n in ['Full-scene/scene-manifest.json','Bund-quality-viewer.html',*earlier,*assets]:assert hashlib.sha256(z.read(n)).hexdigest()==new[n]
report={'version':version,'previousVerifiedHashes':len(old),'newHashes':len(new),'newAssets':len(assets),'priorCumulativeAssets':len(earlier),'actualHoldouts':metrics,'actualWalkViews':2,'dayNightByteIdentical':True,'archiveBytes':zp.stat().st_size,'archiveSHA256':sha(zp)}
(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
