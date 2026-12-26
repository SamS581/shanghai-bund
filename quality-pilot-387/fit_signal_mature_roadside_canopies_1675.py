"""Multi-view visual hull for mature roadside crowns across the Bund
promenade. Use four calibrated source panoramas and semantic vegetation
mask. Conservative, separately labeled geometric inference, not a tree
survey. Existing young plaza trees untouched.
"""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import label,binary_closing,binary_opening,binary_fill_holes
J=Path.cwd()/'quality-pilot-387'/'journey-expansion-1493';O=J/'signal-mature-roadside-canopies-1675';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C'];R=D['R']
delta=np.array([-25.,-2.,5.]);f=delta/np.linalg.norm(delta);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
# Broad seed volume, behind local planted plaza and across the roadway;
# no newly navigable area. Portion with known near building context.
step=.7;X=np.arange(70,190.01,step);Y=np.arange(-.5,22.01,step);Z=np.arange(480,635.01,step)
grid=np.stack(np.meshgrid(X,Y,Z,indexing='ij'),-1);shape=grid.shape[:3];P=grid.reshape(-1,3).astype('f4')
support=np.zeros(len(P),np.uint8);eligible=np.zeros(len(P),np.uint8);rgbSum=np.zeros((len(P),3),np.float32)
for i in (60,62,65,73):
 q=P-C[i];depth=q@f;px=np.rint(449.5+600*(q@r)/np.maximum(depth,1.)).astype(int);py=np.rint(299.5-600*(q@u)/np.maximum(depth,1.)).astype(int);ok=(depth>8)&(px>=0)&(px<900)&(py>=0)&(py<600)
 ix=np.flatnonzero(ok);q2=q[ix];loc=q2@R[i];loc/=np.linalg.norm(loc,axis=1,keepdims=True);theta=np.arctan2(loc[:,0],-loc[:,2])%(2*np.pi);el=np.arcsin(np.clip(loc[:,1],-1,1))
 labels=np.asarray(Image.open(J/'west-full-masks-1564'/f'camera-{i:02d}-labels.png'));h,w=labels.shape;lab=labels[np.clip(np.rint((.5-el/np.pi)*h-.5).astype(int),0,h-1),np.rint(theta/(2*np.pi)*w-.5).astype(int)%w]
 im=np.asarray(Image.open(J/'signal-west-native-facade-1674'/f'source{i}-west-photo-private.jpg').convert('RGB')).astype('f4');colors=im[py[ix],px[ix]];rr,gg,bb=colors.T;gray=colors.mean(1)
 green=((gg>rr*.88)&(gg>bb*1.02)&(gray<135)&(gray>10))
 good=(lab==8)&green;eligible[ix]+=1;support[ix[good]]+=1;rgbSum[ix[good]]+=colors[good]
 print('camera',i,'eligible',len(ix),'vegetation-support',int(good.sum()))
# Require four views if all available or three with one occlusion/uncertain.
m=((support>=3)&(eligible>=3)).reshape(shape)
m=binary_opening(m,structure=np.ones((2,2,2)));m=binary_closing(m,structure=np.ones((2,2,2)));m= binary_fill_holes(m)
lab,n=label(m);sizes=np.bincount(lab.ravel());keep=sizes>=35;keep[0]=False;m=keep[lab];idx=np.flatnonzero(m.ravel())
out=P[idx];col=rgbSum[idx]/np.maximum(1,support[idx,None]);sup=support[idx]
rep={'voxelPitchM':step,'testedVoxelCount':len(P),'crossSupportedCrownVoxels':len(out),'threeOrFourSupportVoxels':int((sup>=3).sum()),'fourSupportVoxels':int((sup>=4).sum()),'connectedComponents':int(keep.sum()),'componentBounds':[],'sourceTrainCameraIndices':[60,62,65,73],'reserveCameraCandidate':70,'limits':'Physical foliage hull constrained by semantic vegetation and dark-green color in four photographs. Visual hull can overestimate hidden or overlapping crowns; individual branches and species remain inferred. No exact tree census.'}
for t in np.flatnonzero(keep):
 a=P[np.flatnonzero(lab.ravel()==t)];rep['componentBounds'].append({'voxelCount':len(a),'minXYZ':np.min(a,0).tolist(),'maxXYZ':np.max(a,0).tolist(),'medianXYZ':np.median(a,0).tolist()})
rep['componentBounds'].sort(key=lambda q:-q['voxelCount']);np.savez_compressed(O/'mature-crown-hull-private.npz',V=out,RGB=col,support=sup,component=lab.ravel()[idx],pitch=step)
(O/'mature-crown-hull-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps({k:v for k,v in rep.items()if k!='componentBounds'},indent=2));print(rep['componentBounds'][:8])
# Render projected diagnostic on source65, not a final scene render.
i=65;a=Image.open(J/'signal-west-native-facade-1674'/f'source{i}-west-photo-private.jpg').convert('RGB');dr=ImageDraw.Draw(a);q=out-C[i];de=q@f;px=449.5+600*(q@r)/de;py=299.5-600*(q@u)/de
for x,y in zip(px[::9],py[::9]):
 if 0<=x<900 and 0<=y<600:dr.point((float(x),float(y)),fill=(235,255,85))
a.save(O/'source65-visual-hull-private.jpg',quality=93)
