"""Compare the fixed training-calibrated proxies on three entire withheld
panoramas. No reference pixels from these images change calibration."""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from landmark_depth_proxies import mesh
cv2.setNumThreads(1);P,F=mesh();axes=np.array([[1446.49533333,462.26766667],[1607.05285714,347.28857143],[1453.86185185,271.00222222]])
dist=np.linalg.norm(P[:,None,[0,2]]-axes[None,:,:],axis=2);groups=np.argmin(dist,axis=1);use=dist.min(1)<110
faces=[F[(groups[F]==i).all(1)&use[F].all(1)] for i in range(3)]
m=json.load(open('three-towers-320/triangulated.json'));new=P.copy();params=[]
for i,(key,H) in enumerate([('ShanghaiRoof',632),('SWFCroof',492),('JinMaoTip',420.5)]):
 a=np.array(m[key]['worldM']);sel=use&(groups==i);dx=a[[0,2]]-axes[i];new[np.ix_(sel,[0,2])]+=dx;new[sel,1]*=a[1]/H;params.append({'tower':key,'originalAxisXZ':axes[i].tolist(),'correctedAxisXZ':a[[0,2]].tolist(),'heightKnot':float(a[1]),'oldHeight':H})
poses=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'],key=lambda q:q['cameraLocalM'][2]);out=Path('three-towers-320');grid=Image.new('RGB',(960,1650),'#242424');D=ImageDraw.Draw(grid)
def proj(P,q,W,H):
 C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld']);v=(P-C)@Q;n=np.linalg.norm(v,axis=1);u=(np.arctan2(v[:,0],-v[:,2])%(2*np.pi))*W/(2*np.pi)-.5;y=(.5-np.arcsin(np.clip(v[:,1]/n,-1,1))/np.pi)*H-.5;return u,y
for j,k in enumerate([5,15,25]):
 q=poses[k];assert q['role']=='holdout'
 with Image.open('full-originals/'+q['id']+'.jpg') as im:
  W,H=im.size;u0,y0=proj(P,q,W,H);u1,y1=proj(new,q,W,H);cx=np.median(u0[use]);u0=(u0-cx+W/2)%W-W/2+cx;u1=(u1-cx+W/2)%W-W/2+cx;x0=int(min(u0[use].min(),u1[use].min()))-40;x1=int(max(u0[use].max(),u1[use].max()))+40;yt=int(min(y0[use].min(),y1[use].min()))-25;yb=int(max(y0[use].max(),y1[use].max()))+15;xx=np.arange(x0,x1)%W;I=np.array(im.convert('RGB'))[yt:yb][:,xx].copy()
 for i,(u,y,label) in enumerate([(None,None,'Withheld photograph'),(u0,y0,'Original map proxies'),(u1,y1,'Calibrated proxies')]):
  A=I.copy()
  if u is not None:
   coord=np.rint(np.stack([u-x0,y-yt],1)).astype('i4')
   for g,tr in enumerate(faces):
    mask=np.zeros(I.shape[:2],'u1')
    for t in tr:cv2.fillConvexPoly(mask,coord[t],255)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(A,contours,-1,[(255,55,55),(75,255,75),(90,180,255)][g],2)
  tile=Image.fromarray(A);tile.thumbnail((310,520),Image.Resampling.LANCZOS);x=i*320;y=j*550;grid.paste(tile,(x+(320-tile.width)//2,y+25));D.text((x+8,y+6),label,fill='white')
grid.save(out/'heldout-calibration.jpg',quality=92)
(out/'calibration.json').write_text(json.dumps({'landmarks':params,'limits':'Training ray triangulation of approximate roof/aperture/spire points; visual verification across three entire withheld panoramas. Parametric profiles approximate, no integrated render yet.'},indent=2))
