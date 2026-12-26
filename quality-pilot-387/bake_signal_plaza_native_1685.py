"""Bake native rectilinear source photos onto exact previously selected
plaza triangle surfaces, requiring two semantic-static, photometrically
agreeing cameras. Retain physical fallback where unsupported.
"""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import map_coordinates,distance_transform_edt
from itertools import combinations
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';S=J/'signal-west-native-facade-1674';D=J/'signal-plaza-paving-bands-candidate';O=J/'signal-plaza-native-1685';O.mkdir(exist_ok=True)
d=np.load(D/'continuous-plaza-geometry-v1-private.npz');V,F,ST=d['V'],d['F'],d['ST'];meta=json.load(open(D/'continuous-plaza-geometry-v1-public.json'))
bounds=np.array(meta['observedAtlasBoundsST']);lo,hi=bounds;scale=38.;W,H=np.ceil((hi-lo)*scale).astype(int);xs=lo[0]+(np.arange(W)+.5)*(hi[0]-lo[0])/W;ys=hi[1]-(np.arange(H)+.5)*(hi[1]-lo[1])/H
xyz=np.full((H,W,3),np.nan,np.float32);classes=np.full((H,W),255,np.uint8)
for k,f in enumerate(F):
 t=ST[f];v=V[f];ix=np.flatnonzero((xs>=t[:,0].min()-1e-5)&(xs<=t[:,0].max()+1e-5));iy=np.flatnonzero((ys>=t[:,1].min()-1e-5)&(ys<=t[:,1].max()+1e-5))
 if not len(ix) or not len(iy):continue
 A=np.stack((t[1]-t[0],t[2]-t[0]),1)
 if abs(np.linalg.det(A))<1e-9:continue
 a,b=np.meshgrid(xs[ix],ys[iy]);q=np.stack([a-t[0,0],b-t[0,1]],-1)@np.linalg.inv(A).T;valid=(q[:,:,0]>=-1e-5)&(q[:,:,1]>=-1e-5)&(q.sum(2)<=1+1e-5)
 r,c=np.where(valid);p=v[0]+q[r,c,0,None]*(v[1]-v[0])+q[r,c,1,None]*(v[2]-v[0]);xyz[iy[r],ix[c]]=p;classes[iy[r],ix[c]]=d['M'][k]
ips=np.flatnonzero(np.isfinite(xyz[:,:,0]).ravel());P=xyz.reshape(-1,3)[ips];C0=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=C0['C'],C0['R'];f=np.array([-25.,-2.,5.]);f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
cols=[];eligible=[];ds=[];train=[60,63,64,65,66,67,68,69,73];rows=[];camera_list=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
for i in train:
 q=P-C[i];de=q@f;px=899.5+1200*(q@r)/np.maximum(de,1e-5);py=599.5-1200*(q@u)/np.maximum(de,1e-5);vis=(de>1)&(px>2)&(px<1797)&(py>2)&(py<1197)
 loc=q@R[i];loc/=np.linalg.norm(loc,axis=1,keepdims=True);theta=np.arctan2(loc[:,0],-loc[:,2])%(2*np.pi);el=np.arcsin(np.clip(loc[:,1],-1,1));lab=np.asarray(Image.open(J/'west-full-masks-1564'/f'camera-{i:02d}-labels.png'));h,w=lab.shape;mask=(lab==0)|(lab==1);dist=distance_transform_edt(mask);m=map_coordinates(dist,((.5-el/np.pi)*h-.5,theta/(2*np.pi)*w-.5),order=1,mode='wrap');vis &= m>1.5
 im=np.asarray(Image.open(S/f'source{i}-west-architecture-alpha-private.png').convert('RGB'),dtype=np.float32)/255
 rgb=np.stack([map_coordinates(im[:,:,j],(py,px),order=1,mode='nearest') for j in range(3)],1)
 # Conservative static pavement color excludes saturated road markings,
 # foliage and people missed by coarse semantic masks.
 sat=rgb.max(1)-rgb.min(1);lum=rgb.mean(1);vis&=(sat<.22)&(lum>.12)&(lum<.94)
 cols.append(rgb);eligible.append(vis);ds.append(de);rows.append({'camera':i,'eligibleTexels':int(vis.sum())})
cols=np.array(cols);eligible=np.array(eligible);ds=np.array(ds)
# Choose closest agreeing pair, with small penalty for grazing/distant sources.
new=np.zeros((len(P),4),np.float32);bestscore=np.full(len(P),np.inf);support=np.zeros(len(P),bool)
for a,b in combinations(range(len(train)),2):
 diff=np.abs(cols[a]-cols[b]).mean(1);good=eligible[a]&eligible[b]&(diff<.075)
 score=diff+.0003*(np.abs(ds[a])+np.abs(ds[b]));sel=good&(score<bestscore);support|=good;bestscore[sel]=score[sel]
 wa=1/np.maximum(np.abs(ds[a,sel]),2);t=1/np.maximum(np.abs(ds[b,sel]),2);new[sel,:3]=(cols[a,sel]*wa[:,None]+cols[b,sel]*t[:,None])/(wa+t)[:,None];new[sel,3]=np.clip((.075-diff[sel])/.032,0,1)
atlas=np.zeros((H*W,4),np.float32);atlas[ips]=new;atlas=atlas.reshape(H,W,4)
# Fade edges inward, never fill unsupported.
dist=distance_transform_edt(atlas[:,:,3]>0);atlas[:,:,3]*=np.clip(dist/3,0,1)
Image.fromarray(np.uint8(np.clip(atlas,0,1)*255+.5),'RGBA').save(O/'plaza-native-rgba-private.png')
area=(hi[0]-lo[0])*(hi[1]-lo[1])/(W*H);r={'trainCameras':train,'candidateReserveCameras':[62,70],'atlasDimensions':[int(W),int(H)],'texelPitchM':float(np.sqrt(area)),'existingGeometryAreaRasterM2':float(len(P)*area),'observedCorroboratedAreaM2':float(support.sum()*area),'strongAlphaAreaM2':float((atlas[:,:,3]>.5).sum()*area),'cameraSamples':rows,'boundsST':bounds.tolist(),'limits':'Native radiance only on actual selected existing triangles. Coarse semantic mask, color agreement 0.075 mean RGB, minimum two views; source geometry was inferred outside measured hull; no additional walkable area. No new texture at unsupported texels. Candidate reserve not unused in older global models.'}
(O/'plaza-native-public.json').write_text(json.dumps(r,indent=2));print(r)
