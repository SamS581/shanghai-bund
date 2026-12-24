"""Package only after actual selected-rail+night integration is verified.
Night geometry/sky derived from user-authorized photos remains PRIVATE; do
not publish this ZIP/assets/camera metadata to GitHub. Day/dusk exact parity.
"""
import json,sys,zipfile,hashlib,numpy as np
from pathlib import Path
from PIL import Image
version=sys.argv[1] if len(sys.argv)>1 else '0.374';base=Path('release372');o=Path('night-rail-browser-373');out=Path('release-night-rail-update');out.mkdir(exist_ok=True);r=json.load(open(o/'results/report.json'));cases=json.load(open(o/'cases.json'));assert [x['case'] for x in r['results']]==[x['label'] for x in cases] and not r['errors'] and not r['network'] and r['navigation']['violations']==0 and r['navigation']['count']==4958
for x in r['results']:
 s=x['sort'];assert s['active']>0 and not s['dirty'] and not s['sorting'] and s['displayVersion']==s['currentVersion'];assert x['scene']['lightingMode']==next(y['mode'] for y in cases if y['label']==x['case'])
 if x['scene']['lightingMode']=='night':assert x['scene']['nightFacadeLandmark']['visible'] and x['scene']['upperLandmark']['visible'] and x['scene']['nightFacadeLandmark']['projected']
 else:assert not x['scene']['nightFacadeLandmark']['visible']
parity=[]
for name in ['extended-walk-B','selected-rail-day']:
 a=np.array(Image.open('selected-rail-browser-361/settled-results/'+name+'.png'));b=np.array(Image.open(o/'results'/(name+'.png')));assert np.array_equal(a,b),name;parity.append(name)
# Original independent two full photo night holds already evaluated in actual CP369.
qa=json.load(open('night-combined-browser-366/actual-report.json'));assert all(all(x['candidate'][k]<x['baseline'][k] for k in ['wholeMAE','upperMAE','lowerMAE','skyMAE']) for x in qa['views'])
cr=json.load(open('night-combined-browser-366/results/report.json'));assert len(cr['results'])==3 and not cr['errors'] and not cr['network'];assert all(x['sort']['displayVersion']==x['sort']['currentVersion'] and not x['sort']['dirty'] and not x['sort']['sorting'] for x in cr['results'])
sha=lambda p:hashlib.file_digest(open(p,'rb'),'sha256').hexdigest();old=json.load(open(base/'exact-update-sha256.json'));assert len(old)==1280
for n,h in old.items():assert sha(base/n)==h,n
fs=o/'candidate/Full-scene';m=json.load(open(fs/'scene-manifest.json'));prior=json.load(open(base/'Full-scene/scene-manifest.json'));assert {k for k,v in m.items() if prior.get(k)!=v}=={'version','splat','lightingVariants','upperLandmarks','nightFacadeLandmarks'};assert m['railDetail']==prior['railDetail'] and m['nativePavingDetail']==prior['nativePavingDetail'];m['version']=version;M=json.dumps(m,separators=(',',':')).encode();html=o/'candidate/Bund-quality-viewer.html';new=dict(old);new['Full-scene/scene-manifest.json']=hashlib.sha256(M).hexdigest();new['Bund-quality-viewer.html']=sha(html)
assets=sorted(p for p in fs.iterdir() if not (base/'Full-scene'/p.name).exists());assert len(assets)==32
for p in assets:new['Full-scene/'+p.name]=sha(p)
assert len(new)==1312
prev=Path('restores/Bund-v0.372-Cumulative-Update-for-v0.292.zip')
with zipfile.ZipFile(prev) as pz:
 names=[n for n in pz.namelist() if n.startswith('Full-scene/') and n!='Full-scene/scene-manifest.json'];assert len(names)==97
 for n in names:assert hashlib.sha256(pz.read(n)).hexdigest()==old[n],n
readme=f"""Shanghai Bund v{version} cumulative update for v0.292.
Extract into the SAME folder containing v0.292 or any later version. Merge Full-scene and replace Bund-quality-viewer.html, scene-manifest.json, exact-update-sha256.json and README-UPDATE.txt.
Includes all v0.372 improvements plus the measured nighttime urban haze, corrected high tower geometry and supported lower nighttime photographic surfaces. Day and dusk retain byte-identical tested walking views. Not complete lifelike quality. PRIVATE USER-ONLY release: contains derivative owner photographic textures and private projection metadata; do not publish or redistribute. Original public panoramas and derivatives: Mapillary / andreymaznyak, CC BY-SA 4.0. Other assets retain original source attributions.
"""
zpath=out/f'Bund-v{version}-Cumulative-Update-for-v0.292.zip'
with zipfile.ZipFile(prev) as pz,zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 z.writestr('Full-scene/scene-manifest.json',M);z.write(html,'Bund-quality-viewer.html')
 for n in names:z.writestr(n,pz.read(n))
 for p in assets:z.write(p,'Full-scene/'+p.name)
 z.writestr('exact-update-sha256.json',json.dumps(new,indent=2));z.writestr('README-UPDATE.txt',readme)
with zipfile.ZipFile(zpath) as z:
 assert z.testzip() is None
 for n in names+['Full-scene/'+p.name for p in assets]+['Full-scene/scene-manifest.json','Bund-quality-viewer.html']:assert hashlib.sha256(z.read(n)).hexdigest()==new[n],n
report={'version':version,'priorHashes':len(old),'newHashes':len(new),'newPrivateAssets':len(assets),'archiveBytes':zpath.stat().st_size,'archiveSHA256':sha(zpath),'actualIntegratedViews':len(r['results']),'dayDuskByteIdentical':parity,'navigation':r['navigation'],'independentNightQA':qa};(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
