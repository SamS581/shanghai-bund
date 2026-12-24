"""Cumulative verified rail-only update from v354. Exact hash verification
and fully settled six-view smoke (A,C,F,B translated, B day/night). The
independent 256px A/B/F tests must already pass fixed and whole-frame gates."""
from pathlib import Path
import json,sys,zipfile,hashlib
version=sys.argv[1] if len(sys.argv)>1 else '0.369';base=Path('release354');o=Path('selected-rail-browser-361');out=Path('release-rail-update');out.mkdir(exist_ok=True);r=json.load(open(o/'settled-results/report.json'));cases=json.load(open(o/'settled-cases-192.json'));assert [x['case'] for x in r['results']]==[x['label'] for x in cases] and not r['errors'] and not r['network'] and r['navigation']['violations']==0 and r['navigation']['count']==4958
for x in r['results']:
 s=x['sort'];assert s['active']>0 and not s['dirty'] and not s['sorting'] and s['displayVersion']==s['currentVersion'];assert x['scene']['lightingMode']==next(y['mode'] for y in cases if y['label']==x['case'])
q=json.load(open(o/'decision.json'));assert q['chosenSegments']==['A','B','F'] and q['addedDetailedM']==42
sha=lambda p:hashlib.file_digest(open(p,'rb'),'sha256').hexdigest();old=json.load(open(base/'exact-update-sha256.json'));assert len(old)==1280
for n,h in old.items():assert sha(base/n)==h,n
fs=o/'candidate/Full-scene';m=json.load(open(fs/'scene-manifest.json'));prior=json.load(open(base/'Full-scene/scene-manifest.json'));test=json.loads(json.dumps(m));test['version']=prior['version'];test['railDetail']=prior['railDetail'];assert test==prior;assert [x['id'] for x in m['railDetail']['segments']]==['A','B','F']
m['version']=version;M=json.dumps(m,separators=(',',':')).encode();html=o/'candidate/Bund-quality-viewer.html';new=dict(old);new['Full-scene/scene-manifest.json']=hashlib.sha256(M).hexdigest();new['Bund-quality-viewer.html']=sha(html);assert len(new)==1280
prev=Path('release-paving-update/Bund-v0.354-Cumulative-Update-for-v0.292.zip')
with zipfile.ZipFile(prev) as pz:
 names=[n for n in pz.namelist() if n.startswith('Full-scene/') and n!='Full-scene/scene-manifest.json'];assert len(names)==97
 for n in names:assert hashlib.sha256(pz.read(n)).hexdigest()==old[n],n
readme=f"""Shanghai Bund v{version} cumulative update for v0.292.
Extract into the SAME folder containing v0.292 or any later version. Merge Full-scene and replace Bund-quality-viewer.html, scene-manifest.json, exact-update-sha256.json and README-UPDATE.txt.
Includes all v0.354 improvements plus 42m of additional locally detailed railing, with 30.6m directly supported rail path. A/B/F were independently checked; C rejected. No new raw photo assets. Day/dusk/night functional checks passed; still incomplete photorealism. Original panoramas and derivative public textures: Mapillary / andreymaznyak, CC BY-SA 4.0. Other assets retain original source attributions.
"""
zpath=out/f'Bund-v{version}-Cumulative-Update-for-v0.292.zip'
with zipfile.ZipFile(prev) as pz,zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 z.writestr('Full-scene/scene-manifest.json',M);z.write(html,'Bund-quality-viewer.html')
 for n in names:z.writestr(n,pz.read(n))
 z.writestr('exact-update-sha256.json',json.dumps(new,indent=2));z.writestr('README-UPDATE.txt',readme)
with zipfile.ZipFile(zpath) as z:
 assert z.testzip() is None
 for n in names+['Full-scene/scene-manifest.json','Bund-quality-viewer.html']:assert hashlib.sha256(z.read(n)).hexdigest()==new[n],n
report={'version':version,'priorHashes':len(old),'newHashes':len(new),'newAssets':0,'archiveBytes':zpath.stat().st_size,'archiveSHA256':sha(zpath),'independentRailQA':q,'actualViews':len(r['results']),'navigation':r['navigation']};(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
