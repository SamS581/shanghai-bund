"""World-aligned training-only dusk sky fit, preserving actual sky color. Remove
obstruction contamination using semantic erosion and per-direction consensus.
Missing lower sky is a bounded smooth extrapolation of the observed sky."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image
from scipy.ndimage import gaussian_filter,distance_transform_edt
cv2.setNumThreads(2);out=Path('quality-pilot-387');P=json.load(open('capture/poses.json'))['poses'];poses=[q for q in P if q['role']=='train'];poses=sorted(poses,key=lambda q:q['cameraLocalM'][2])[::6]
H,W=384,768;Y,X=np.mgrid[:H,:W].astype('f4');a=(X+.5)/W*2*np.pi;el=(.5-(Y+.5)/H)*np.pi;ray=np.stack([np.cos(el)*np.sin(a),np.sin(el),-np.cos(el)*np.cos(a)],-1);cols=[];ms=[]
for p in poses:
 q=ray@np.asarray(p['rotationCameraToWorld']);n=np.linalg.norm(q,axis=-1);I=np.asarray(Image.open('capture/train/'+p['id']+'-rgb.webp').convert('RGB'));L=np.asarray(Image.open('capture/train/'+p['id']+'-labels.png'));u=((np.arctan2(q[...,0],-q[...,2])%(2*np.pi))*I.shape[1]/(2*np.pi)-.5).astype('f4');v=((.5-np.arcsin(q[...,1]/n)/np.pi)*I.shape[0]-.5).astype('f4');c=cv2.remap(I,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
 lx=((np.arctan2(q[...,0],-q[...,2])%(2*np.pi))*L.shape[1]/(2*np.pi)-.5).astype('f4');ly=((.5-np.arcsin(q[...,1]/n)/np.pi)*L.shape[0]-.5).astype('f4');l=cv2.remap(L,lx,ly,cv2.INTER_NEAREST,borderMode=cv2.BORDER_WRAP)
 k=cv2.erode(np.uint8(l==10),np.ones((5,5),'u1'))>0;k&=el>.025;cols.append(c.astype('f4'));ms.append(k)
A=np.stack(cols);M=np.stack(ms);count=M.sum(0);vals=np.where(M[...,None],A,np.nan)
with np.errstate(all='ignore'):med=np.nanmedian(vals,axis=0)
known=count>=max(2,len(poses)//2);med=np.nan_to_num(med)
# Fit a smooth actual sky at each elevation using cyclic azimuth interpolation.
# Never extrapolate a high-order polynomial beneath the skyline; missing lower
# elevation receives the last reliably observed sky, not ground colour.
from scipy.ndimage import gaussian_filter1d
fit=np.full((H,W,3),np.nan,'f4');xs=np.arange(W)
for j in range(H//2):
 k=known[j].copy()
 if k.sum()<max(20,W*.04):continue
 # Reject contamination from nearby architecture and equirect seam outliers.
 # Real sunset azimuth variation is smooth, and broadband colour stays bounded.
 v=med[j,k];center=np.median(v,axis=0);k&=(np.max(abs(med[j]-center),axis=1)<70)
 if k.sum()<20:continue
 loc=xs[k]
 for ch in range(3):
  vals=med[j,k,ch];fit[j,:,ch]=np.interp(xs,np.r_[loc-W,loc,loc+W],np.tile(vals,3))
 fit[j]=gaussian_filter1d(fit[j],sigma=7,axis=0,mode='wrap')
validRows=np.where(np.isfinite(fit[:,0,0]))[0]
for x in range(W):
 for ch in range(3):fit[:,x,ch]=np.interp(np.arange(H),validRows,fit[validRows,x,ch])
fit=gaussian_filter(fit,sigma=(1.3,4.,0),mode=('nearest','wrap','nearest'))
# Only blend corroborated sky that is compatible with the fitted real sky.
same=known&(np.max(abs(med-fit),axis=-1)<14)
mix=np.clip(distance_transform_edt(same)/6,0,1)[...,None]*.65
img=np.uint8(np.clip(fit*(1-mix)+med*mix,0,255))
Image.fromarray(img).save(out/'dusk-sky-global-485.png')
report={'source':'Mapillary andreymaznyak CC BY-SA4.0 frozen prepared TRAIN panoramas only, sampled across complete route','trainingViews':len(poses),'supportedSkyPixels':int(known.sum()),'resolution':[W,H],'limits':'Direct observed sky consensus where supported. Missing lower sky gently extrapolated in azimuth/elevation, no ground colour or foreground geometry.'};(out/'dusk-sky-global-485-report.json').write_text(json.dumps(report,indent=2));print(report)
