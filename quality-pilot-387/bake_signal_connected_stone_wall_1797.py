"""Corroborated wall-color evidence on pre-fit measured geometry, no reserve image colors."""
import json,numpy as np
from pathlib import Path
from PIL import Image
from scipy.ndimage import map_coordinates,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-connected-parapet-1783';D=J/'signal-middle-parapet-1780';C=J/'signal-south-parapet-views-1769';B=J/'signal-south-parapet-next-1773';A=J/'signal-south-stone-parapet-1767';old=json.load(open(A/'parapet-join-private.json'));fit=json.load(open(D/'joint-middle-wall-public.json'));P=np.vstack([np.array([q['wallTopXYZ']for q in old]),np.array(fit['wallTopXYZ'])]);Y=np.r_[np.array([q['wallBaseY']for q in old]),np.array(fit['wallBaseXYZ'])[:,1]];z=np.linspace(P[0,2],P[-1,2],550);x=np.interp(z,P[:,2],P[:,0]);y=np.interp(z,P[:,2],P[:,1]);yb=np.interp(z,P[:,2],Y);u=np.linspace(0,1,64);V=np.stack([np.broadcast_to(x,(len(u),len(z))),yb[None,:]+u[:,None]*(y-yb)[None,:],np.broadcast_to(z,(len(u),len(z)))],-1)
e=np.stack([np.gradient(x),np.gradient(z)],-1);e/=np.linalg.norm(e,axis=1)[:,None];n=np.stack([e[:,1],-e[:,0]],1)
cams={q['row']:q for q in json.load(open(C/'parapet-camera-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(B/'parapet-camera-public.json'))['views']if q['row']>=81});train=[71,73,74,75,76,77,81,83,84,86];colors=[];valid=[]
for i in train:
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);up=np.cross(r,f);v=V-c;dep=v@f;px=(q['W']-1)/2+q['F']*(v@r)/dep;py=(q['H']-1)/2-q['F']*(v@up)/dep;src=C if i<81 else B;im=np.array(Image.open(src/f'source{i}-parapet-private.jpg'),np.float32)/255;rgb=np.stack([map_coordinates(im[:,:,k],(py,px),order=1,mode='constant',cval=0)for k in range(3)],-1)
 normal=(c[[0,2]]-V[:,:,[0,2]])*n[None,:,:];front=normal.sum(2)>1
 ok=(dep>3)&(dep<29)&front&(px>5)&(px<q['W']-5)&(py>540)&(py<q['H']-10)&(rgb.max(2)-rgb.min(2)<.145)&(rgb.mean(2)>.22)&(rgb.mean(2)<.88)
 colors.append(rgb);valid.append(ok)
C0=np.stack(colors);M=np.stack(valid)
with np.errstate(invalid='ignore'):med=np.nanmedian(np.where(M[...,None],C0,np.nan),axis=0);dif=np.nanmean(abs(C0-med),axis=-1)
agree=M&(dif<.07);support=agree.sum(0)>=3
sep=np.zeros_like(support)
for i in range(len(train)):
 for j in range(i+1,len(train)):
  if np.linalg.norm(np.array(cams[train[i]]['C'])-cams[train[j]]['C'])>=4:sep|=agree[i]&agree[j]&(np.mean(abs(C0[i]-C0[j]),axis=-1)<.11)
support&=sep
rgb=np.sum(np.where(agree[...,None],C0,0),axis=0)/np.maximum(agree.sum(0)[...,None],1)
# Low frequency measured color modulation only: not a photographic emission texture and no ghost edges in final.
num=gaussian_filter(rgb*support[...,None],(1.5,2,0));den=gaussian_filter(support.astype(float),(1.5,2));smooth=num/np.maximum(den[...,None],1e-7);alpha=gaussian_filter(support.astype(float),1.0)*support
rgba=np.dstack([smooth,alpha]);Image.fromarray(np.uint8(np.clip(rgba[::-1]*255,0,255))).save(O/'connected-stone-color-private.png')
out={'limits':'Low-frequency training photo color only on measured wall plane. Max low-saturation agreement, at least three separated camera observations, transparent unobserved area. Intended as physically shaded albedo modulation, no dusk photo emission.','trainingRows':train,'longitudinalZRange':[float(z[0]),float(z[-1])],'supportTexels':int(support.sum()),'totalTexels':int(support.size),'texturePrivateFile':'connected-stone-color-private.png'}
(O/'connected-stone-color-public.json').write_text(json.dumps(out,indent=2));print(out)
