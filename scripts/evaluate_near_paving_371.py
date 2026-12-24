"""Compare exact previous atlas and two training-only 1cm variants on
original wholly withheld perspective views, with one fixed observed mask
for all variants. CPU appearance-only; no new browser geometry."""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
cv2.setNumThreads(1)
import sys
tag=sys.argv[1] if len(sys.argv)>1 else 'B';folder,idx={'A':('near-rail-held-344',3),'B':('near-rail-held-344',4),'F':('near-rail-held-340',4)}[tag];root=Path('release354/Full-scene');o=Path('near-paving-371-'+tag);m=json.load(open(root/'scene-manifest.json'));r=json.load(open(o/'report.json'));spec=next(t for t in m['coherentPavement']['tiles'] if t['tile']==r['tile']);old=np.array(Image.open(root/spec['file']).convert('RGBA'),'f4')/255;new=[np.array(Image.open(o/f).convert('RGBA'),'f4')/255 for f in ['paving-1cm-consensus.png','paving-1cm-sharp.png']];a,b,c=m['pavement']['planeBands'][r['band']]['planeYXZ']
views=[json.load(open(folder+'/views.json'))[idx]];poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']}
def sample(im,bounds,tex,P):
 x0,z0,*_=bounds;u=((P[...,0]-x0)/tex-.5).astype('f4');v=((P[...,2]-z0)/tex-.5).astype('f4');return cv2.remap(im,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
res=[];grid=Image.new('RGB',(1252,405),'#222') # 4 cropped images, 313 wide
for i,q in enumerate(views):
 W,H=q['size'];f=q['intrinsics'][0];C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);Y,X=np.mgrid[0:H,0:W].astype('f4');d=np.stack([(X+.5-W/2)/f,(Y+.5-H/2)/f,np.ones_like(X)],-1)@R
 t=(a*C[0]+b*C[2]+c-C[1])/(d[...,1]-a*d[...,0]-b*d[...,2]+1.e-12);P=C+t[...,None]*d;ref=np.array(Image.open(f'{folder}/rail-{idx}.jpg').convert('RGB'),'f4')/255
 oldp=sample(old,spec['boundsXZ'],spec['texelM'],P);p=[sample(im,r['boundsXZ'],r['texelM'],P) for im in new]
 role=poses[q['photoId']];assert role['role']=='holdout';lab=np.array(Image.open(Path('capture/holdout')/(q['photoId']+'-labels.png')));rays=d@np.array(role['rotationCameraToWorld']);nn=np.linalg.norm(rays,axis=-1);lu=((np.arctan2(rays[...,0],-rays[...,2])%(2*np.pi))*lab.shape[1]/(2*np.pi)-.5).astype('f4');lv=((.5-np.arcsin(rays[...,1]/nn)/np.pi)*lab.shape[0]-.5).astype('f4');L=cv2.remap(lab,lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP);dy=cv2.remap(cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((7,7),'u1')),lu,lv,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 mask=(t>0)&(t<13)&np.isin(L,[0,1])&(dy==0)&(oldp[...,3]>.995)&(p[0][...,3]>.995)&(p[1][...,3]>.995);mask=cv2.erode(np.uint8(mask),np.ones((5,5),'u1'))>0
 refY=ref@np.array([.2126,.7152,.0722]);gr=np.stack([cv2.Sobel(refY,-1,1,0,ksize=3),cv2.Sobel(refY,-1,0,1,ksize=3)],-1)
 metrics=[]
 for a0 in [oldp,*p]:
  rgb=a0[...,:3];gy=rgb@np.array([.2126,.7152,.0722]);gg=np.stack([cv2.Sobel(gy,-1,1,0,ksize=3),cv2.Sobel(gy,-1,0,1,ksize=3)],-1);metrics.append({'MAE':float(abs(ref-rgb)[mask].mean()),'gradientMAE':float(abs(gr-gg)[mask].mean()),'gradientRMS':float(np.sqrt(np.mean(gg[mask]**2)))})
 res.append({'holdoutOrdinal':i,'fixedPixels':int(mask.sum()),'oldConsensusSharp':metrics})
 # Crop around observed ground region; preserve masked gaps in labeled comparison.
 yy,xx=np.where(mask);box=(max(0,xx.min()-15),max(0,yy.min()-15),min(W,xx.max()+15),min(H,yy.max()+15))
 for j,(rgb,lab0) in enumerate(zip([ref,oldp[...,:3],p[0][...,:3],p[1][...,:3]],['Actual withheld','Prior 2.5cm atlas','1cm consensus','1cm sharp source'])):
  im=Image.fromarray(np.uint8(np.clip(np.where(mask[...,None],rgb,.16),0,1)*255)).crop(box);im.thumbnail((313,380),Image.Resampling.LANCZOS);grid.paste(im,(j*313,i*405+20));ImageDraw.Draw(grid).text((j*313+4,i*405+3),lab0,fill='white')
 print(i,int(mask.sum()),metrics,flush=True)
grid.save(o/'appearance-holdout.jpg',quality=94)
report={'views':res,'meanMAE':[float(np.mean([q['oldConsensusSharp'][j]['MAE'] for q in res])) for j in range(3)],'meanGradientMAE':[float(np.mean([q['oldConsensusSharp'][j]['gradientMAE'] for q in res])) for j in range(3)],'limits':'Same fixed observed pixels, one fully withheld photograph, CPU projection on fitted terrain. Higher-frequency appearance must not be called better if independent error worsens.'};(o/'appearance-report.json').write_text(json.dumps(report,indent=2));print(report)
