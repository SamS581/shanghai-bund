"""Source-ground consistency on a bounded eastward strip at the mapped
Bund west shoreline. Independent reserve source64, fit63/65/66. This is
not a survey; reject unsupported height or non-ground pixels.
"""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import map_coordinates,distance_transform_edt
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-outer-deck-1690';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,R=D['C'],D['R'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));d=np.array(cfg['targetXYZ'])-np.array(cfg['actualWalkingHeightCameraXYZ']);f=d/np.linalg.norm(d);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
# restricted band near observed lamp and original outer ground edge, landward
# of mapped water boundary. Exclude known geometric seam and water.
X,Z=np.meshgrid(np.arange(213.2,218.1,.12),np.arange(529.1,536.1,.12));xz=np.stack([X.ravel(),Z.ravel()],1)
src={}
for i in [63,64,65,66]:
 path=(J/'signal-water-reflection-1689' if i==65 else J/'signal-measured-east-lamp-candidate')/f'source{i}-east-photo-private.jpg';im=np.asarray(Image.open(path).convert('RGB'),np.float32)/255;lab=np.asarray(Image.open(J/'west-full-masks-1564'/f'camera-{i:02d}-labels.png'));m=distance_transform_edt((lab==0)|(lab==1));src[i]=(im,m)
def sample(P,i):
 q=P-C[i];ax=q@f;px=449.5+600*(q@r)/np.maximum(ax,1e-5);py=299.5-600*(q@u)/np.maximum(ax,1e-5);ok=(ax>1)&(px>2)&(px<897)&(py>2)&(py<597)
 loc=q@R[i];loc/=np.linalg.norm(loc,axis=1,keepdims=True);theta=np.arctan2(loc[:,0],-loc[:,2])%(2*np.pi);el=np.arcsin(np.clip(loc[:,1],-1,1));im,m=src[i];H,W=m.shape;prob=map_coordinates(m,((.5-el/np.pi)*H-.5,theta/(2*np.pi)*W-.5),order=1,mode='wrap');rgb=np.stack([map_coordinates(im[:,:,j],(py,px),order=1,mode='nearest')for j in range(3)],1);ok&=(prob>1.3)&(rgb.max(1)-rgb.min(1)<.20)&(rgb.mean(1)>.12)&(rgb.mean(1)<.94);return rgb,ok
rows=[]
for y in np.arange(-4.8,-2.39,.05):
 P=np.c_[xz[:,0],np.full(len(xz),y),xz[:,1]];a={i:sample(P,i)for i in [63,64,65,66]};err=[]
 for j,k in [(63,65),(63,66),(65,66)]:
  m=a[j][1]&a[k][1];v=np.abs(a[j][0]-a[k][0]).mean(1);err+=list(v[m])
 reserves=[]
 for j in [63,65,66]:
  m=a[j][1]&a[64][1];v=np.abs(a[j][0]-a[64][0]).mean(1);reserves+=list(v[m])
 rows.append({'Y':float(y),'trainingPairs':len(err),'trainMedianRGB':float(np.median(err))if err else None,'trainAgree075':int((np.array(err)<.075).sum()),'reservePairs':len(reserves),'reserveMedianRGB':float(np.median(reserves))if reserves else None,'reserveAgree075':int((np.array(reserves)<.075).sum())})
# The primary signal is count of source-corroborated ground samples, not
# lowest error in a vanishingly small set. Report all candidates.
r={'train':[63,65,66],'reserve':64,'testedRegionXZ':[[float(xz[:,0].min()),float(xz[:,1].min())],[float(xz[:,0].max()),float(xz[:,1].max())]],'gridPoints':len(xz),'rows':rows,'limits':'Prior source semantic static masks and cropped RGB, no precise surveyed floor elevation. Height selection is appearance-consistency evidence only; broader geometry and reserve corroboration needed.'};(O/'local-height-sweep-public.json').write_text(json.dumps(r,indent=2));print('best training',[q for q in sorted(rows,key=lambda q:-q['trainAgree075'])[:8]]);print('best reserve',[q for q in sorted(rows,key=lambda q:-q['reserveAgree075'])[:8]])
