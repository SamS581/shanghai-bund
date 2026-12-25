"""Bake real sky-masked photographic dome colors on the fixed fitted surface.
Seven calibrated dusk training views and two CC0 public daylight photos.
Use only visible front-facing roof pixels; unobserved back/ornament stays
physical material. No view-dependent color billboards."""
import cv2,numpy as np,json
from PIL import Image,ImageOps,ImageDraw
from pathlib import Path
cv2.setNumThreads(1)
p=Path('quality-pilot-387');d=p/'hsbc-dome-619';out=p/'hsbc-dome-native-622';out.mkdir(exist_ok=True)
f=json.load(open(d/'dome-fit-620-private.json'));trim=38.35;y0=f['baseY'];yt=f['topY'];R=f['radiusM'];rT=f['topRadiusM'];cx,cz=f['centerXZ']
H,W=256,1024;Y,U=np.mgrid[:H,:W];theta=(U+.5)/W*2*np.pi;y=yt-(Y+.5)/H*(yt-trim);t=(y-y0)/(yt-y0);r=np.sqrt(rT*rT+(R*R-rT*rT)*(1-t*t));P=np.stack([cx+r*np.cos(theta),y,cz+r*np.sin(theta)],-1)
# normal pointing upward and outward, from exact axisymmetric cap derivative
dr=-(R*R-rT*rT)*t/((yt-y0)*np.maximum(r,.01));Norm=np.stack([np.cos(theta),-dr,np.sin(theta)],-1);Norm/=np.linalg.norm(Norm,axis=-1,keepdims=True)
rows=[]
for z,obs in f['observationRows'].items():
 q={str(a['key'].replace('view-','')):a for a in json.load(open(d/'manifest.json'))['sources']}[z];A=np.asarray(Image.open(d/(q['key']+'.jpg')).convert('RGB'));mask=np.zeros(A.shape[:2],'u1');V=np.array(obs);left=V[:,[1,0]];right=V[:,[2,0]][::-1];poly=np.vstack([left,right]);cv2.fillPoly(mask,[np.rint(poly).astype('i4')],255);mask=cv2.erode(mask,np.ones((5,5),'u1'));rows.append(('dusk',q['key'],A,mask,np.array(q['cameraWorldM']),np.array(q['rotationWorldToCamera']),np.array(q['intrinsicsNormalized'])))
for key,path,cal,size,poly in [
 ('2024','commons-day-568/customs-2024-2.jpg','commons-day-568/customs-2024-2-calibration-602-private.json',(600,800),[(93,563),(100,552),(118,540),(132,537),(146,539),(163,550),(172,563),(165,568),(144,565),(121,564),(105,563)]),
 ('2019wide','commons-walk-572/hsbc-walk-3.jpg','commons-walk-572/hsbc-walk-3-calibration-609-private.json',(1200,800),[(64,184),(79,166),(104,151),(124,144),(145,148),(170,163),(188,181),(183,188),(162,183),(137,179),(112,184),(84,184)])]:
 q=json.load(open(p/cal));A=np.asarray(ImageOps.exif_transpose(Image.open(p/path)).convert('RGB'));h,w=A.shape[:2];sc=np.array([w/size[0],h/size[1]]);mask=np.zeros((h,w),'u1');cv2.fillPoly(mask,[np.rint(np.array(poly)*sc).astype('i4')],255);mask=cv2.erode(mask,np.ones((5,5),'u1'));K=np.array(q['K']);intr=np.array([K[0,0]/size[0],K[1,1]/size[1],K[0,2]/size[0],K[1,2]/size[1]]);rows.append(('day',key,A,mask,np.array(q['cameraWorldM']),np.array(q['R']),intr))
rep={}
for mode in ('day','dusk'):
 sums=np.zeros((H,W,3),'f4');weights=np.zeros((H,W),'f4');num=np.zeros((H,W),'u1');detail=[]
 for m,key,A,mask,C,Q,K in rows:
  if m!=mode:continue
  v=(P-C)@Q.T;hh,ww=A.shape[:2];uv=v[...,:2]/v[...,2,None]*K[:2]+K[2:];x=uv[...,0]*ww-.5;yy=uv[...,1]*hh-.5
  front=np.sum((C-P)*Norm,axis=-1)/np.linalg.norm(C-P,axis=-1);ok=(front>.20)&(v[...,2]>0);a=cv2.remap(mask.astype('f4')/255,x.astype('f4'),yy.astype('f4'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*ok
  col=cv2.remap(A,x.astype('f4'),yy.astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT).astype('f4')/255
  # Normalize daylight photos to shared stone color to avoid blue/tan seams.
  if mode=='day' and (a>.9).any():
   med=np.median(col[a>.9],axis=0);col=np.clip(col*np.clip(np.array([.46,.443,.412])/np.maximum(med,.12),.7,1.6),0,1)
  w=a*np.clip(front,0,1)**3;sums+=col*w[...,None];weights+=w;num+=a>.5
  detail.append({'source':key,'frontSupportedTexels':int((a>.5).sum())})
 rgb=sums/np.maximum(weights[...,None],1e-5);alpha=np.clip(weights*2.2,0,1);rgba=np.dstack([np.uint8(np.clip(rgb,0,1)*255),np.uint8(alpha*255)]);Image.fromarray(rgba).save(out/f'dome-{mode}-rgba.png')
 rep[mode]={'supportedTexels':int((alpha>.05).sum()),'multipleViewTexels':int((num>=2).sum()),'totalTexels':W*H,'coverage':float((alpha>.05).mean()),'sources':detail}
rep['geometry']={'trimBaseY':trim,'topY':yt,'centerXZ':[cx,cz],'radiusAtTrimM':float(np.sqrt(rT*rT+(R*R-rT*rT)*(1-((trim-y0)/(yt-y0))**2))),'topRadiusM':rT,'limits':'Measured upper silhouette, trim base modeled behind extant drum; no inferred backside texture or independent day source validation.'}
(out/'bake-report-private.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
