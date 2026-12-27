"""Bake conservative native multiview reflectance variation for the measured heritage façade.
Only manually unoccluded training areas. Preserve physical stone lighting; exclude vegetation/sky/glass."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json,warnings
from scipy.ndimage import map_coordinates,binary_erosion,gaussian_filter,binary_dilation
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-adjacent-heritage-source-1860';O=J/'signal-adjacent-heritage-stone-1869';O.mkdir(exist_ok=True)
fit=json.load(open(J/'signal-adjacent-heritage-fit-1863/heritage-fit-public.json'));P={k:np.array(v)for k,v in fit['pointsXYZ'].items()};cams={q['row']:q for q in json.load(open(A/'heritage-cameras-public.json'))['views']};train=[59,63,67,73]
# Explicit visible portions on front wall: left wing + upper cornice; no tree canopy or active road.
polys={59:[[(300,383),(447,387),(450,420),(403,433),(362,439),(343,471),(344,569),(299,606)],[(607,395),(715,400),(713,420),(629,417)]],
63:[[(250,367),(435,376),(435,405),(382,431),(337,443),(309,446),(302,610),(242,632)],[(592,397),(689,404),(688,431),(619,424)]],
67:[[(260,350),(425,365),(421,399),(352,419),(327,446),(318,620),(247,624)],[(568,407),(637,418),(630,434),(583,429)]],
73:[[(338,355),(449,372),(446,398),(394,412),(368,421),(338,414)],[(301,426),(337,430),(335,572),(300,590)],[(560,413),(604,421),(602,438),(569,431)]]}
def project(row,X):
 q=cams[row];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);d=X-C;z=d@f;return np.stack([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z],-1),z,C
a,b=P['frontLeftCornice'][[0,2]],P['frontRightCornice'][[0,2]];L=np.linalg.norm(b-a);t=(b-a)/L;n=np.array([-t[1],t[0]])
# Fit the real current modeled wall plane, not the loosely measured cornice edge.
audit=json.load(open(J/'signal-adjacent-heritage-audit-1864/heritage-object-audit-private.json'))['objects'];ob=next(o for o in audit if o['name']=='1665 physical coherent near-context facade bodies');pts=[]
for face in ob['localFaces']:
 if face['materialIndex']!=0:continue
 v=np.array(face['XYZ']);c=v.mean(0);nn=np.cross(v[1]-v[0],v[2]-v[0]);nn/=max(np.linalg.norm(nn),1e-9);u=(c[[0,2]]-a)@t;off=(c[[0,2]]-a)@n
 if -.5<u<13.5 and -.5<off<2 and nn[[0,2]]@n>.8:pts.extend(v.tolist())
pts=np.array(pts);uv=(pts[:,[0,2]]-a)@t;ov=(pts[:,[0,2]]-a)@n;coef=np.polyfit(uv,ov,1)
y0=-5.58;y1=18.46;W=1100;H=round(W*(y1-y0)/L);U,Y=np.meshgrid((np.arange(W)+.5)/W,y1-(np.arange(H)+.5)/H*(y1-y0));off=np.polyval(coef,L*U);X=np.stack([a[0]+(b[0]-a[0])*U+n[0]*off,Y,a[1]+(b[1]-a[1])*U+n[1]*off],-1)
raw=[];valid=[]
for i in train:
 im=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'),np.float32)/255;m=Image.new('L',(im.shape[1],im.shape[0]));d=ImageDraw.Draw(m)
 for q in polys[i]:d.polygon(q,fill=255)
 R,G,B=im.transpose(2,0,1);lum=im.mean(2)
 vegetation=(G>R+.02)&(G>B+.035);sel=(np.asarray(m)>0)&~binary_dilation(vegetation,iterations=2)&(R>=G-.015)&(G>=B-.035)&(lum>.25)&(lum<.84)&(R-B<.42);sel=binary_erosion(sel,iterations=2)
 xy,z,C=project(i,X);xx,yy=xy.transpose(2,0,1);v=C-X;cos=(v[...,0]*n[0]+v[...,2]*n[1])/np.linalg.norm(v,axis=-1)
 mask=(z>5)&(xx>2)&(xx<im.shape[1]-3)&(yy>2)&(yy<im.shape[0]-3)&(cos>.18);mask&=map_coordinates(sel.astype(np.float32),(yy,xx),order=0,mode='constant',cval=0)>.5
 raw.append(np.stack([map_coordinates(im[:,:,k],(yy,xx),order=1,mode='nearest')for k in range(3)],-1));valid.append(mask)
raw=np.array(raw);valid=np.array(valid)
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(np.where(valid[...,None],raw,np.nan),axis=0)
med=np.nan_to_num(med);agree=valid&(np.max(abs(raw-med[None]),axis=-1)<.10)
support=np.zeros((H,W),bool)
for j,i in enumerate(train):
 for k,r in enumerate(train[j+1:],j+1):
  if np.linalg.norm(np.array(cams[i]['C'])[[0,2]]-np.array(cams[r]['C'])[[0,2]])>=8:support|=agree[j]&agree[k]
assert support.sum()>1000
base=np.median(med[support],axis=0);col=np.clip(med/np.maximum(base,.1)*np.array([.62,.54,.47]),0,1);alpha=np.clip(gaussian_filter(binary_erosion(support,iterations=1).astype(float),.9),0,.93)
Image.fromarray(np.uint8(np.round(np.concatenate((col,alpha[...,None]),axis=2)*255)),'RGBA').save(O/'front-heritage-stone-private.png')
rep={'limits':'Fixed cornice plane approximate, training-only clear wall areas and color gates; two agreeing cameras >=8m apart. Source-relative physical reflectance, not emissive. The actual front stones and trim positions need physical geometry; unsupported retained procedural.','trainingRows':train,'atlasWH':[W,H],'multiviewSupported':int(support.sum()),'atlasTotal':W*H,'sourceMedianRGB':base.tolist(),'frontXZ':[a.tolist(),b.tolist()],'heightRange':[y0,y1],'actualWallOffsetSlopeAndIntercept':coef.tolist(),'modeledPlaneFitMedianM':float(np.median(abs(ov-np.polyval(coef,uv))))}
(O/'heritage-stone-public.json').write_text(json.dumps(rep,indent=2));print(rep)
