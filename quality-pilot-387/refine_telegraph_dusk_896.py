"""Training-only robust source selection of actual dusk façade pixels.
Multiple-view medoid selection (not color averaging) reduces projecting
foreground lamps/poles labeled building, while preserving native detail.
No optimization on whole-photo holdout."""
import cv2,numpy as np,json
from PIL import Image
from pathlib import Path
cv2.setNumThreads(1);d=Path('quality-pilot-387/telegraph-front-889');r=json.load(open(d/'atlas-892-public.json'));M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']};pose={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};C=np.array(r['centerXZ']);T=np.array(r['alongAxisXZ']);lo,hi=r['alongRangeM'];bottom,top=r['heightRangeM'];W,H=2048,1500;uu,vv=np.meshgrid(np.linspace(lo,hi,W,dtype='f4'),np.linspace(top,bottom,H,dtype='f4'));XZ=C+uu[...,None]*T;P=np.stack([XZ[...,0],vv,XZ[...,1]],-1).astype('f4')
keys=[260,269,251,237,279,218];colors=[];masks=[]
for k in keys:
 q=M[k];po=pose[q['sourceId']];ray=P-np.array(po['cameraLocalM'],'f4');dist=np.linalg.norm(ray,axis=-1);loc=ray@np.array(po['rotationCameraToWorld'],'f4');lon=np.mod(np.arctan2(loc[...,0],-loc[...,2])/(2*np.pi),1);lat=.5-np.arcsin(np.clip(loc[...,1]/dist,-1,1))/np.pi
 im=np.asarray(Image.open(Path('native-route-train')/(q['sourceId']+'.jpg')).convert('RGB'));h,w=im.shape[:2];rgb=cv2.remap(im,(lon*w-.5).astype('f4'),(lat*h-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
 semim=np.asarray(Image.open(Path('capture/train')/(q['sourceId']+'-labels.png')));sem=semim[np.clip((lat*semim.shape[0]).astype(int),0,semim.shape[0]-1),(lon*semim.shape[1]).astype(int)%semim.shape[1]]
 ok=np.isin(sem,[2,6,7])&(vv>-2.0)&(vv<16.8);ok=cv2.erode(ok.astype('u1'),np.ones((5,5),'u1'))>0
 # Explicit native source foreground light/signal masks in crop coordinates,
 # chosen by visual inspection of source images only (never holdout).
 cam=np.array(q['cameraWorldM'],'f4');v=(P-cam)@np.array(q['rotationWorldToCamera'],'f4').T;uv=v[...,:2]/v[...,2:3]*q['focalPx']+np.array(q['imageSize'],'f4')/2
 manual={260:[(678,466,756,864),(571,469,608,520)],269:[(610,465,678,864)],251:[(666,470,738,864),(478,456,522,600)],237:[(737,451,802,864),(520,460,555,864)],279:[(515,470,570,640),(625,450,664,635)],218:[(482,455,553,864),(790,467,840,864)]}
 for x0,y0,x1,y1 in manual.get(k,[]):ok&=~((uv[...,0]>=x0)&(uv[...,0]<=x1)&(uv[...,1]>=y0)&(uv[...,1]<=y1))
 colors.append(rgb);masks.append(ok)
# Per-row tile medoid, with small preference for frontal near sources.
C0=np.stack(colors);V=np.stack(masks);n=V.sum(0);out=np.zeros((H,W,3),'u1');ma=n>0
for y in range(0,H,128):
 sl=slice(y,min(y+128,H));a=C0[:,sl].astype('f4');ok=V[:,sl];count=ok.sum(0);score=np.zeros(ok.shape,'f4')
 for i in range(len(keys)):
  for j in range(len(keys)):
   if i==j:continue
   dist=np.sum(np.abs(a[i]-a[j]),axis=-1)/3;score[i]+=np.minimum(dist,75)*ok[j]
  score[i]/=np.maximum(count-1,1);score[i]+=i*.8;score[i,~ok[i]]=1e5
 pick=score.argmin(0);out[sl]=np.take_along_axis(a,pick[None,...,None],axis=0)[0].astype('u1')
rgba=np.dstack([out,ma.astype('u1')*255]);Image.fromarray(rgba).save(d/'dusk-front-896-rgba.png');old=np.array(Image.open(d/'dusk-front-892-rgba.png'));rep={'sourceViews':keys,'coverage':float(ma.mean()),'multiSourceCoverage':float((n>=2).mean()),'previousCoverage':float((old[...,3]>0).mean()),'changedSelectedPixels':int(np.sum((old[...,3]>0)&ma&np.any(np.abs(old[...,:3].astype(int)-out.astype(int))>8,axis=-1))),'limits':'Source-only medoid across building-segmented and explicit foreground-masked training views; lower area added, residual vegetation or geometry mismatch may remain. Actual validation required.'};(d/'dusk-896-public.json').write_text(json.dumps(rep,indent=2));print(rep)
im=Image.fromarray(rgba);im.thumbnail((1024,768));oldim=Image.fromarray(old);oldim.thumbnail((1024,768));canvas=Image.new('RGB',(2048,800),'#202020');canvas.paste(oldim,(0,20),oldim.getchannel('A'));canvas.paste(im,(1024,20),im.getchannel('A'));canvas.save(d/'dusk-896-proof-private.jpg',quality=94)
