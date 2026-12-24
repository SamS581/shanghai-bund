"""Select actual measured dusk 1cm pavement patch only after exact
alternate-light parity and fully sorted independent browser checks."""
import json,sys,zipfile,hashlib,numpy as np
from pathlib import Path
from PIL import Image
version=sys.argv[1] if len(sys.argv)>1 else '0.354';base=Path('release348');o=Path('paving-browser-349');out=Path('release-paving-update');out.mkdir(exist_ok=True)
for v,n in [('baseline-results',3),('candidate-results',3),('alternate-results',2)]:
 r=json.load(open(o/v/'report.json'));assert len(r['results'])==n and not r['errors'] and not r['network'] and r['navigation']['violations']==0
 for row in r['results']:
  s=row['sort'];assert s['active']>0 and not s['dirty'] and not s['sorting'] and s['displayVersion']==s['currentVersion']
  if v=='candidate-results':assert row['scene']['ground']['nativePavingActive']
  if v=='alternate-results':assert not row['scene']['ground']['nativePavingActive']
for n in ['combined-day','combined-night']:
 a=np.array(Image.open('combined-browser-347/results/'+n+'.png'));b=np.array(Image.open(o/'alternate-results'/(n+'.png')));assert np.array_equal(a,b),n
qa=json.load(open(o/'actual-report.json'));assert all(q['candidate']['pavingMAE']<q['baseline']['pavingMAE'] and q['candidate']['wholeMAE']<q['baseline']['wholeMAE'] for q in qa['views'])
sha=lambda p:hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()
old=json.load(open(base/'exact-update-sha256.json'));assert len(old)==1279
for n,h in old.items():assert sha(base/n)==h,n
fs=o/'candidate/Full-scene';m=json.load(open(fs/'scene-manifest.json'));prior=json.load(open(base/'Full-scene/scene-manifest.json'))
copy=json.loads(json.dumps(m));copy['version']=prior['version'];copy.pop('nativePavingDetail');assert copy==prior
m['version']=version;M=json.dumps(m,separators=(',',':')).encode();html=o/'candidate/Bund-quality-viewer.html';name=m['nativePavingDetail']['file'];f=fs/name;new=dict(old);new['Full-scene/scene-manifest.json']=hashlib.sha256(M).hexdigest();new['Bund-quality-viewer.html']=sha(html);new['Full-scene/'+name]=sha(f);assert len(new)==1280
prev=Path('release-combined-update/Bund-v0.348-Cumulative-Update-for-v0.292.zip')
with zipfile.ZipFile(prev) as pz:
 names=[n for n in pz.namelist() if n.startswith('Full-scene/') and n!='Full-scene/scene-manifest.json'];assert len(names)==96
 for n in names:assert hashlib.sha256(pz.read(n)).hexdigest()==old[n],n
readme=f"""Shanghai Bund v{version} cumulative update for v0.292.
Extract into the SAME folder containing v0.292 or any later version. Merge Full-scene and replace Bund-quality-viewer.html, scene-manifest.json, exact-update-sha256.json and README-UPDATE.txt.
Includes all v0.348 improvements plus actual independently corroborated 1cm photo paving in a 216 square-meter dusk-only patch near measured railing. Day/night unchanged; localized foreground detail, not lifelike quality. Original panoramas and derivative public textures: Mapillary / andreymaznyak, CC BY-SA 4.0. Other assets retain original source attributions.
"""
zpath=out/f'Bund-v{version}-Cumulative-Update-for-v0.292.zip'
with zipfile.ZipFile(prev) as pz,zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 z.writestr('Full-scene/scene-manifest.json',M);z.write(html,'Bund-quality-viewer.html')
 for n in names:z.writestr(n,pz.read(n))
 z.write(f,'Full-scene/'+name);z.writestr('exact-update-sha256.json',json.dumps(new,indent=2));z.writestr('README-UPDATE.txt',readme)
with zipfile.ZipFile(zpath) as z:
 assert z.testzip() is None
 for n in names+['Full-scene/'+name,'Full-scene/scene-manifest.json','Bund-quality-viewer.html']:assert hashlib.sha256(z.read(n)).hexdigest()==new[n],n
report={'version':version,'priorHashes':len(old),'newHashes':len(new),'newAssets':1,'archiveBytes':zpath.stat().st_size,'archiveSHA256':sha(zpath),'duskPavingQA':qa,'byteIdenticalDayNight':True};(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
