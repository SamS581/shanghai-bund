"""Produce a fixed source-relative texture for the actual tarpaulin on the central historic pediment.
Estimated vertical plane using the observed gable corner positions, no heldout colors."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json,warnings
from scipy.ndimage import map_coordinates,binary_erosion,gaussian_filter,binary_dilation
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-adjacent-heritage-source-1860';O=J/'signal-adjacent-heritage-gable-1869';O.mkdir(exist_ok=True)
fit=json.load(open(J/'signal-adjacent-heritage-fit-1863/heritage-fit-public.json'));P={k:np.array(v)for k,v in fit['pointsXYZ'].items()};cams={q['row']:q for q in json.load(open(A/'heritage-cameras-public.json'))['views']};train=[59,63,67,73]
# Covers texture on the actual draped beige-gray tarpaulin, not sky, window, canopy or roof next door.
polys={59:[[(458,357),(532,335),(610,358),(605,397),(578,408),(550,402),(529,390),(498,410),(466,399)]],63:[[(435,349),(521,328),(596,357),(592,397),(567,410),(539,402),(521,391),(498,405),(469,411),(441,396)]],67:[[(427,351),(508,331),(568,367),(562,397),(535,404),(513,397),(495,388),(476,405),(451,397),(435,383)]],73:[[(450,358),(512,345),(553,373),(550,396),(533,404),(514,395),(498,405),(475,398),(453,381)]]}
def project(row,X):
 q=cams[row];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);d=X-C;z=d@f;return np.stack([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z],-1),z,C
a,b=P['frontLeftCornice'][[0,2]],P['frontRightCornice'][[0,2]];t=(b-a)/np.linalg.norm(b-a);n=np.array([-t[1],t[0]])
pts=np.array([P[k][[0,2]]for k in ['mainGableLeft','mainGableApex','mainGableRight']]);along=(pts-a)@t;off=(pts-a)@n;x0,x1=along.min(),along.max();normal=float(np.median(off));aa=a+t*x0+n*normal;bb=a+t*x1+n*normal
# Evaluate the actual draped mesh depth from its known geometry in world-fixed horizontal/height coordinates.
from scipy.interpolate import LinearNDInterpolator
audit=json.load(open(J/'signal-adjacent-heritage-audit-1864/heritage-object-audit-private.json'))['objects'];ob=next(o for o in audit if o['name']=='1679 source constrained adjoining gable wing');verts=np.unique(np.array([v for f in ob['localFaces'] if f['materialIndex']==2 for v in f['XYZ']]),axis=0);u=(verts[:,[0,2]]-a)@t;nn=(verts[:,[0,2]]-a)@n
interp=LinearNDInterpolator(np.stack([u,verts[:,1]],axis=-1),nn,fill_value=np.nan)
y0,y1=15.5,22.6;W=640;H=round(W*(y1-y0)/(x1-x0));U,Y=np.meshgrid((np.arange(W)+.5)/W,y1-(np.arange(H)+.5)/H*(y1-y0));x=x0+(x1-x0)*U;depth=interp(x,Y);surfaceValid=np.isfinite(depth);depth=np.nan_to_num(depth,nan=normal);X=np.stack([a[0]+t[0]*x+n[0]*depth,Y,a[1]+t[1]*x+n[1]*depth],-1)
raw=[];valid=[]
for i in train:
 im=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'),np.float32)/255;m=Image.new('L',(im.shape[1],im.shape[0]));d=ImageDraw.Draw(m)
 for q in polys[i]:d.polygon(q,fill=255)
 R,G,B=im.transpose(2,0,1);lum=im.mean(2);sel=(np.asarray(m)>0)&(R>=G-.020)&(G>=B-.05)&(lum>.22)&(lum<.76)&(R-B<.30);sel=binary_erosion(sel,iterations=1)
 xy,z,C=project(i,X);xx,yy=xy.transpose(2,0,1);v=C-X;cos=(v[...,0]*n[0]+v[...,2]*n[1])/np.linalg.norm(v,axis=-1)
 mask=surfaceValid&(z>5)&(xx>2)&(xx<im.shape[1]-3)&(yy>2)&(yy<im.shape[0]-3)&(cos>.18);mask&=map_coordinates(sel.astype(np.float32),(yy,xx),order=0,mode='constant',cval=0)>.5
 raw.append(np.stack([map_coordinates(im[:,:,k],(yy,xx),order=1,mode='nearest')for k in range(3)],-1));valid.append(mask)
raw=np.asarray(raw);valid=np.asarray(valid)
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(np.where(valid[...,None],raw,np.nan),axis=0)
med=np.nan_to_num(med);agree=valid&(np.max(abs(raw-med[None]),axis=-1)<.11);support=np.zeros((H,W),bool)
for j,i in enumerate(train):
 for k,r in enumerate(train[j+1:],j+1):
  if np.linalg.norm(np.array(cams[i]['C'])[[0,2]]-np.array(cams[r]['C'])[[0,2]])>=8:support|=agree[j]&agree[k]
assert support.sum()>1000
base=np.median(med[support],axis=0);col=np.clip(med/np.maximum(base,.1)*np.array([.51,.46,.40]),0,1);alpha=np.clip(gaussian_filter(binary_erosion(support,iterations=1).astype(float),.9),0,.93);Image.fromarray(np.uint8(np.round(np.concatenate((col,alpha[...,None]),axis=2)*255)),'RGBA').save(O/'front-gable-cloth-private.png')
rep={'limits':'Estimated gable front plane, manual visible tarp masks from training only, ≥2 agreeing cameras separated8m; source-relative physical reflectance. Unsupported regions procedural.','atlasWH':[W,H],'frontXZ':[aa.tolist(),bb.tolist()],'heightRange':[y0,y1],'sampledTexturePixels':int(support.sum()),'sourceMedianRGB':base.tolist(),'planeNormalOffsetM':normal,'actualMeshSamples':len(verts),'interpolatedSurfaceTexels':int(surfaceValid.sum())}
(O/'heritage-gable-material-public.json').write_text(json.dumps(rep,indent=2));print(rep)
