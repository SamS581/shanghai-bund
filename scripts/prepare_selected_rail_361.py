"""Select only measured rail segments independently improving BOTH whole-frame
and fixed railing-region error. C rejected due visible water seam. Reuse
v354 cumulative base, no new texture asset and no other manifest changes."""
from pathlib import Path
import os,shutil,json,hashlib,numpy as np
from PIL import Image
base=Path('release354');out=Path('selected-rail-browser-361');out.mkdir(exist_ok=True);src=Path('extended-rail-browser-353');qa=Path('extended-rail-qa-353');rows=[]
for tag in 'ABCF':
 name=f'extended-held-{tag}';ref=np.array(Image.open(qa/(name+'-ref.png')).convert('RGB'),dtype=np.float32)/255;mask=np.array(Image.open(qa/(name+'-mask.png')))>0
 ds=['baseline-results256','candidate-results'] if tag in 'AB' else ['baseline-resultsCF','candidate-resultsCF'];m=[]
 for d in ds:
  r=json.load(open(src/d/'report.json'));assert not r['errors'] and not r['network'] and r['navigation']['violations']==0;v=next(q for q in r['results'] if q['case']==name);assert v['sort']['displayVersion']==v['sort']['currentVersion'] and not v['sort']['dirty'] and not v['sort']['sorting'];im=np.array(Image.open(src/d/(name+'.png')).convert('RGB'),dtype=np.float32)/255;assert im.shape==ref.shape;de=abs(im-ref);m.append({'fixedMAE':float(de[mask].mean()),'wholeMAE':float(de.mean())})
 accepted=m[1]['fixedMAE']<m[0]['fixedMAE'] and m[1]['wholeMAE']<m[0]['wholeMAE'];rows.append({'segment':tag,'pixels':int(mask.sum()),'baseline':m[0],'candidate':m[1],'accepted':accepted})
assert [q['segment'] for q in rows if q['accepted']]==['A','B','F'];old=json.load(open(base/'Full-scene/scene-manifest.json'));new=json.loads(json.dumps(old));r=json.load(open(src/'rail-detail.json'));r['segments']=[x for x in r['segments'] if x['id'] in 'ABF'];r['limits']=old['railDetail']['limits']+'; three additional local sections validated on fixed and full-photo heldouts. Two independently weak fits and C rejected. Repeated estimated fixtures remain explicitly identified.';new['railDetail']=r;new['version']='0.361-candidate';
for variant in ['baseline','candidate']:
 fs=out/variant/'Full-scene';fs.mkdir(parents=True,exist_ok=True)
 for p in (base/'Full-scene').iterdir():
  if p.is_file() and not (fs/p.name).exists():os.link(p,fs/p.name)
 p=out/variant/'Bund-quality-viewer.html';shutil.copyfile(src/'candidate/Bund-quality-viewer.html',p)
 if variant=='candidate':
  p=fs/'scene-manifest.json';p.unlink();p.write_text(json.dumps(new,separators=(',',':')))
report={'rows':rows,'chosenSegments':['A','B','F'],'addedDetailedM':sum(s['rangeZ'][1]-s['rangeZ'][0] for s in r['segments']),'addedSupportedRailM':sum(s['supportedRailM'] for s in r['segments']),'rejectedC':'Visible water seam, whole image error worsened.','newAssets':0,'limits':'Selection from completed v353 comparisons; full selected manifest must be retested in browser with v354 pavement.'};(out/'decision.json').write_text(json.dumps(report,indent=2));print(report)
cases=json.load(open('extended-rail-qa-353/cases.json'));extra=json.load(open('combined-browser-347/cases.json'));# C excluded parity, F selected, actual near B translated, modes and previous native patch station.
chosen=[q for q in cases if q['label'] in ['extended-held-A','extended-held-B','extended-held-C','extended-held-F','extended-walk-B']]+[q for q in extra if q['mode'] in ['day','night']];(out/'cases.json').write_text(json.dumps(chosen,indent=2))
