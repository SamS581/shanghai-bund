"""Cumulative selected repair package, gated on independently tested
rail, water and facade layers plus an integrated three-mode walk."""
import json,hashlib,zipfile,sys
from pathlib import Path
from PIL import Image
import numpy as np
version=sys.argv[1] if len(sys.argv)>1 else '0.347'
base=Path('release335');o=Path('combined-browser-347');fs=o/'candidate/Full-scene';out=Path('release-combined-update');out.mkdir(exist_ok=True)
r=json.load(open(o/'results/report.json'));assert len(r['results'])==3 and not r['errors'] and not r['network'] and r['navigation']['violations']==0
for v in r['results']:
 s=v['sort'];assert s['active']>0 and not s['sorting'] and not s['dirty'] and s['displayVersion']==s['currentVersion']
 assert v['scene']['fixtures']['measuredPiers']==2
assert {v['case'] for v in r['results']}=={'combined-dusk','combined-day','combined-night'}
sha=lambda p:hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
old=json.load(open(base/'exact-update-sha256.json'));assert len(old)==1255
for n,h in old.items():assert sha(base/n)==h,n
m=json.load(open(fs/'scene-manifest.json'));prior=json.load(open(base/'Full-scene/scene-manifest.json'))
copy=json.loads(json.dumps(m));copy['version']=prior['version'];copy.pop('railDetail');copy.pop('eastFacadeLandmarks');copy['environment'].pop('duskDirectionalReflectionMix');assert copy==prior
assert m['railDetail']['version']==2 and m['eastFacadeLandmarks']['modes']==['dusk'] and m['environment']['duskDirectionalReflectionMix']==1
m['version']=version;M=json.dumps(m,separators=(',',':')).encode();html=o/'candidate/Bund-quality-viewer.html';d=m['railDetail'];e=m['eastFacadeLandmarks']
assets=[d['stoneFrontFile'],d['stoneCurbFile'],d['bin']['frontFile'],e['file']]+[q[k] for q in e['projection']['sources'] for k in ['colorFile','depthFile']];assert len(assets)==24 and len(set(assets))==24
files={'Full-scene/'+n:fs/n for n in assets};new=dict(old);new['Full-scene/scene-manifest.json']=hashlib.sha256(M).hexdigest();new['Bund-quality-viewer.html']=sha(html)
for n,f in files.items():assert n not in old;new[n]=sha(f)
assert len(new)==1279
prev=Path('release-upper-update/Bund-v0.335-Cumulative-Update-for-v0.292.zip')
with zipfile.ZipFile(prev) as pz:
 names=[n for n in pz.namelist() if n.startswith('Full-scene/') and n!='Full-scene/scene-manifest.json'];assert len(names)==72
 for n in names:assert hashlib.sha256(pz.read(n)).hexdigest()==old[n]
readme=f"""Shanghai Bund v{version} cumulative update for v0.292.
Extract into the SAME folder containing v0.292 or any later version. Merge Full-scene and replace Bund-quality-viewer.html, scene-manifest.json, exact-update-sha256.json and README-UPDATE.txt. Open Bund-quality-viewer.html.
Includes prior tower fixes, supported lower skyline photograph patches, more coherent actual dusk reflection mapping, and a localized 23.55m reconstructed railing with actual stone and bin textures, two fitted piers and lamp locations. Most of the railing and foreground are still approximate. Day/night share the physical railing geometry; only dusk uses the new photographic reflections and lower skyline layer. Original public panoramas and extracted textures: Mapillary / andreymaznyak, CC BY-SA 4.0. Other assets retain original source attributions. This is a reconstruction preview, not lifelike quality.
"""
zpath=out/f'Bund-v{version}-Cumulative-Update-for-v0.292.zip'
with zipfile.ZipFile(prev) as pz,zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 z.writestr('Full-scene/scene-manifest.json',M);z.write(html,'Bund-quality-viewer.html')
 for n in names:z.writestr(n,pz.read(n))
 for n,f in files.items():z.write(f,n)
 z.writestr('exact-update-sha256.json',json.dumps(new,indent=2));z.writestr('README-UPDATE.txt',readme)
with zipfile.ZipFile(zpath) as z:
 assert z.testzip() is None
 for n in names+list(files)+['Full-scene/scene-manifest.json','Bund-quality-viewer.html']:assert hashlib.sha256(z.read(n)).hexdigest()==new[n],n
report={'version':version,'priorHashes':len(old),'newHashes':len(new),'priorCumulativeAssets':len(names),'newAssets':24,'archiveBytes':zpath.stat().st_size,'archiveSHA256':sha(zpath),'combinedActualNavigation':r['navigation'],'rail':json.load(open('rail-browser-343/actual-report.json')),'water':json.load(open('water-browser-342/actual-report.json')),'east':json.load(open('east-browser-333/actual-report.json'))};(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
