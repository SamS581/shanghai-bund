"""Fixed appearance evidence on the corrected triangulated shaft; no reserve RGB used."""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-guangming-1768';A=J/'signal-guangming-shaft-1778';O=J/'signal-guangming-shaft-atlas-1786';O.mkdir(exist_ok=True);a=json.load(open(A/'shaft-outline-public.json'));P=np.array(a['footprintXZ']);cams={q['row']:q for q in json.load(open(D/'guangming-context-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(A/'shaft-training-extra-public.json'))['views']});train=[q['row']for q in a['rows']if q['role']=='train'];imgs={}
for i in train:
 p=D/f'source{i}-guangming-private.jpg';p=p if p.exists()else A/p.name;imgs[i]=np.asarray(Image.open(p),np.float32)/255
def project(i,V):
 q=cams[i];C=np.asarray(q['C']);f=np.asarray(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=V-C;z=v@f;return (q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z,z
sign=np.sign(np.sum(P[:,0]*np.roll(P[:,1],-1)-P[:,1]*np.roll(P[:,0],-1)));out={'limits':'Fixed corrected 3D surfaces. Twelve training images, ≥3 agreeing genuinely separated cameras and sky/vegetation exclusion; no holdout RGB. Pick sharpest/most frontal corroborated source rather than blending all sources. Real appearance remains dusk, physical fallback when unsupported. Atlas not yet selected.','trainingRows':train,'reserveRows':[62,69,70],'walls':[]}
# Visible two major planes and narrow bevel. Rear faces physical only.
for k,j in [(1,2),(2,3),(3,4)]:
 a,b=P[k],P[j];e=b-a;L=np.linalg.norm(e);n=np.array([e[1],-e[0]])/L*sign;lo,hi=25.5,100.2;W=max(30,round(L*10));H=round((hi-lo)*8);u,v=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);xz=a+u[...,None]*e;V=np.stack([xz[...,0],hi-v*(hi-lo),xz[...,1]],-1);colors=[];weights=[];valid=[]
 for i in train:
  C=np.asarray(cams[i]['C']);ray=C[[0,2]]-xz;frontal=(ray@n)/np.linalg.norm(ray,axis=-1);x,y,z=project(i,V);im=imgs[i]
  rgb=np.stack([map_coordinates(im[:,:,q],(y,x),order=1,mode='constant',cval=0)for q in range(3)],-1);rr,gg,bb=rgb.transpose(2,0,1);sky=(bb-rr>.10)&(bb-gg>.025)&(rr>.32)&(bb>.55);foliage=(gg>rr*1.12+.01)&(gg>bb*1.13+.01)
  ok=(frontal>.18)&(z>0)&(y>205)&(y<695)&(x>350)&(x<750)&~sky&~foliage
  # near-ground crown/neighbor overlaps lack cross-camera consensus and should not project.
  ok&=(V[:,:,1]>31)|((rgb.mean(2)>.24)&(rgb.mean(2)<.88))
  colors.append(rgb.astype(np.float32));valid.append(ok);weights.append(np.where(ok,frontal/np.maximum(z,1),0).astype(np.float32))
 colors=np.stack(colors);valid=np.stack(valid);weights=np.stack(weights)
 with np.errstate(invalid='ignore'):med=np.nanmedian(np.where(valid[...,None],colors,np.nan),axis=0)
 dif=np.nanmean(np.abs(colors-med),axis=-1);agree=valid&(dif<.095)
 support=(agree.sum(0)>=3);sep=np.zeros_like(support)
 for i in range(len(train)):
  for j2 in range(i+1,len(train)):
   if np.linalg.norm(np.asarray(cams[train[i]]['C'])-cams[train[j2]]['C'])>=12:sep|=agree[i]&agree[j2]&(np.mean(np.abs(colors[i]-colors[j2]),axis=-1)<.14)
 support&=sep
 # Reliable median across agreeing observations; retain high-frequency source detail when nearest color agrees tightly.
 best=np.argmax(np.where(agree,weights,0),axis=0);yy,xx=np.indices(support.shape);bestRGB=colors[best,yy,xx];stable=np.mean(np.abs(bestRGB-med),axis=-1)<.055
 rgb=np.where(stable[...,None],bestRGB,med);rgb=np.nan_to_num(rgb);alpha=gaussian_filter(support.astype(np.float32),.65)*support
 name=f'shaft-{k}-{j}-private.png';rgba=np.dstack([rgb,alpha]);rgba[~support,:3]=0;Image.fromarray(np.uint8(np.clip(rgba*255,0,255))).save(O/name)
 # A supported texture can guide the window grid with a robust rectified median intensity field.
 out['walls'].append({'edge':[k,j],'widthM':float(L),'heightM':hi-lo,'supportedTexels':int(support.sum()),'totalTexels':int(support.size),'texturePrivateFile':name,'quadXYZ':[[a[0],lo,a[1]],[b[0],lo,b[1]],[b[0],hi,b[1]],[a[0],hi,a[1]]]});print(k,j,support.sum(),support.size,flush=True)
(O/'shaft-atlas-public.json').write_text(json.dumps(out,indent=2))
