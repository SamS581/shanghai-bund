"""Combine only separately validated candidates after actual fully sorted
water and rail tests. Keep latest delivered v0.335 untouched."""
import json,os,shutil,numpy as np
from pathlib import Path
from PIL import Image
def validate(p,n,nav=False):
 r=json.load(open(p/'report.json'));assert len(r['results'])==n and not r['errors'] and not r['network'],p
 for x in r['results']:
  s=x['sort'];assert s['active']>0 and not s['sorting'] and not s['dirty'] and s['displayVersion']==s['currentVersion'],p
 if nav:assert r['navigation']['violations']==0 and r['navigation']['minClearance']>=.719 and r['navigation']['minWidth']>5.8,p
 return r
rail=Path('rail-browser-343');validate(rail/'candidate-results',3,True);validate(rail/'alternate-results',2,True)
r=json.load(open(rail/'actual-report.json'));assert all(v['refined']['railMAE']<v['baseline']['railMAE'] and v['refined']['wholeMAE']<v['baseline']['wholeMAE'] for v in r['views'][:2])
water=Path('water-browser-342');qa=Path('water-browser-qa-342');validate(water/'baseline-results',3);validate(water/'candidate-results',3)
rows=[]
for k in (2,13,25):
 n=f'water-{k}';ref=np.array(Image.open(qa/(n+'-ref.png')).convert('RGB'),float)/255;mask=np.array(Image.open(qa/(n+'-mask.png')))>0;d=[]
 for v in ('baseline','candidate'):
  im=np.array(Image.open(water/(v+'-results')/(n+'.png')).convert('RGB'),float)/255;e=abs(im-ref);d.append([float(e[mask].mean()),float(e.mean())])
 rows.append({'name':n,'fixedPixels':int(mask.sum()),'baselineMaskWhole':d[0],'candidateMaskWhole':d[1]})
assert all(q['candidateMaskWhole'][0]<q['baselineMaskWhole'][0] for q in rows),rows
(water/'actual-report.json').write_text(json.dumps({'views':rows,'meanMaskBaseline':float(np.mean([q['baselineMaskWhole'][0] for q in rows])),'meanMaskCandidate':float(np.mean([q['candidateMaskWhole'][0] for q in rows]))},indent=2))
east=Path('east-browser-333');er=json.load(open(east/'actual-report.json'));assert all(q['candidateMaskRegionWhole'][0]<q['baselineMaskRegionWhole'][0] for q in er['views'])
base=rail/'candidate';out=Path('combined-browser-347/candidate');fs=out/'Full-scene';fs.mkdir(parents=True,exist_ok=True)
for p in (base/'Full-scene').iterdir():
 if p.is_file() and not (fs/p.name).exists():os.link(p,fs/p.name)
shutil.copyfile(base/'Bund-quality-viewer.html',out/'Bund-quality-viewer.html')
m=json.load(open(fs/'scene-manifest.json'));wm=json.load(open(water/'candidate/Full-scene/scene-manifest.json'));em=json.load(open(east/'candidate/Full-scene/scene-manifest.json'))
m['environment']['duskDirectionalReflectionMix']=wm['environment']['duskDirectionalReflectionMix'];m['eastFacadeLandmarks']=em['eastFacadeLandmarks'];m['version']='0.347-candidate'
src=east/'candidate/Full-scene';e=m['eastFacadeLandmarks'];assets=[e['file']]+[q[k] for q in e['projection']['sources'] for k in ('colorFile','depthFile')]
for n in assets:
 if not (fs/n).exists():shutil.copyfile(src/n,fs/n)
(fs/'scene-manifest.json').unlink();(fs/'scene-manifest.json').write_text(json.dumps(m,separators=(',',':')))
case=json.load(open('rail-browser-qa-338/rail-walk.json'))[0];cases=[]
for mode in ('dusk','day','night'):q=dict(case);q['mode']=mode;q['label']='combined-'+mode;cases.append(q)
(out.parent/'cases.json').write_text(json.dumps(cases,indent=2));print('combined',len(list(fs.iterdir())),rows)
