"""Three locally observed high-res paving candidates. Frozen actual 192px
A/B/F holdout masks and references independent of render. Existing v372
A/F baseline exact same cases; baseline B run separately. Candidates only
where CPU color holdout improved, keep prior tile10. No new geometry."""
from pathlib import Path
import json,os,shutil,cv2,numpy as np
from PIL import Image
base=Path('release372');qa=Path('paving-qa-375');qa.mkdir(exist_ok=True);out=Path('paving-browser-375');out.mkdir(exist_ok=True);m=json.load(open(base/'Full-scene/scene-manifest.json'));g=m['pavement'];ps={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};S=192;selected=[];cases=[];metrics=[];Q=json.load(open('extended-rail-qa-353/cases.json'))
for tag,(folder,idx) in {'A':('near-rail-held-344',3),'B':('near-rail-held-344',4),'F':('near-rail-held-340',4)}.items():
 src=Path('near-paving-371-'+tag);r=json.load(open(src/'report.json'));e=json.load(open(src/'appearance-report.json'));improvement=e['meanMAE'][1]<e['meanMAE'][0];metrics.append({'segment':tag,'observedAreaM2':r['observedAreaM2'],'trainViews':r['trainViews'],'priorMAE':e['meanMAE'][0],'consensusMAE':e['meanMAE'][1],'priorGradientMAE':e['meanGradientMAE'][0],'consensusGradientMAE':e['meanGradientMAE'][1],'candidate':improvement});
 if not improvement:continue
 spec=next(x for x in m['coherentPavement']['tiles'] if x['tile']==r['tile']);a,b,c=g['planeBands'][r['band']]['planeYXZ'];old=np.array(Image.open(base/'Full-scene'/spec['file']).convert('RGBA'));new=np.array(Image.open(src/'paving-1cm-consensus.png').convert('RGBA'));root=Path(folder);q=json.load(open(root/'views.json'))[idx];W,H=q['size'];f=q['intrinsics'][0];C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);Y,X=np.mgrid[0:H,0:W].astype('f4');d=np.stack([(X+.5-W/2)/f,(Y+.5-H/2)/f,np.ones_like(X)],-1)@R;t=(a*C[0]+b*C[2]+c-C[1])/(d[...,1]-a*d[...,0]-b*d[...,2]+1.e-12);P=C+t[...,None]*d
 def sample(im,bounds,tex):
  x0,z0,*_=bounds;u=((P[...,0]-x0)/tex-.5).astype('f4');v=((P[...,2]-z0)/tex-.5).astype('f4');return cv2.remap(im[...,3],u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
 role=ps[q['photoId']];assert role['role']=='holdout';lab=np.asarray(Image.open(Path('capture/holdout')/(q['photoId']+'-labels.png')));rays=d@np.array(role['rotationCameraToWorld']);nn=np.linalg.norm(rays,axis=-1);lu=((np.arctan2(rays[...,0],-rays[...,2])%(2*np.pi))*lab.shape[1]/(2*np.pi)-.5).astype('f4');lv=((.5-np.arcsin(rays[...,1]/nn)/np.pi)*lab.shape[0]-.5).astype('f4');L=cv2.remap(lab,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dy=cv2.remap(cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((7,7),'u1')),lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);x0,z0,x1,z1=r['boundsXZ'];margin=np.minimum.reduce([P[...,0]-x0,P[...,2]-z0,x1-P[...,0],z1-P[...,2]]);mask=(t>0)&(t<13)&np.isin(L,[0,1])&(dy==0)&(sample(old,spec['boundsXZ'],spec['texelM'])>253)&(sample(new,r['boundsXZ'],r['texelM'])>253)&(margin>.25);mask=cv2.erode(np.uint8(mask)*255,np.ones((5,5),'u1'));off=(W-H)//2;mask=cv2.resize(mask[:,off:off+H],(S,S),interpolation=cv2.INTER_NEAREST);mask=cv2.erode(mask,np.ones((3,3),'u1'));name=f'extended-held-{tag}';Image.fromarray(mask).save(qa/(name+'-mask.png'));Image.open(root/f'rail-{idx}.jpg').crop((off,0,off+H,H)).resize((S,S),Image.Resampling.LANCZOS).save(qa/(name+'-ref.png'));case=next(x for x in Q if x['label']==name);cases.append(case);metrics[-1]['fixedPixels192']=int((mask>0).sum());assert metrics[-1]['fixedPixels192']>1000
 asset=f'paving-1cm-{r["tile"]}-375.png';selected.append((src/'paving-1cm-consensus.png',{'tile':r['tile'],'file':asset,'boundsXZ':r['boundsXZ'],'dimensions':r['dimensions'],'texelM':r['texelM'],'observedAreaM2':r['observedAreaM2'],'source':f'{r["trainViews"]} actual original training panoramas, 2+ corroborated, no holdouts; dusk only'}));print(tag,metrics[-1],flush=True)
assert len(selected)>=1;html=Path('paving-browser-371/candidate/Bund-quality-viewer.html')
for v in ['baseline','candidate']:
 fs=out/v/'Full-scene';fs.mkdir(parents=True,exist_ok=True)
 for p in (base/'Full-scene').iterdir():
  if p.is_file() and not(fs/p.name).exists():os.link(p,fs/p.name)
 shutil.copyfile(html,out/v/'Bund-quality-viewer.html')
 if v=='candidate':
  doc=json.loads(json.dumps(m));doc['version']='0.375-candidate';doc['nativePavingDetail']=[m['nativePavingDetail']]+[s for _,s in selected];p=fs/'scene-manifest.json';tmp=fs/'manifest-new.tmp';tmp.write_text(json.dumps(doc,separators=(',',':')));tmp.replace(p)
  for p,s in selected:shutil.copyfile(p,fs/s['file'])
(qa/'cases.json').write_text(json.dumps(cases,indent=2));(qa/'baseline-B.json').write_text(json.dumps([q for q in cases if q['label']=='extended-held-B'],indent=2));(out/'setup-report.json').write_text(json.dumps({'sourceMetrics':metrics,'selectedCandidateTiles':[s['tile'] for _,s in selected],'limits':'CPU holdout color improvement, gradient MAE can worsen; actual same-view browser test required, no selection on CPU alone.'},indent=2));print('candidate',len(selected))
