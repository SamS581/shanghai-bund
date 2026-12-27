"""Source-informed, explicitly inferred PBR stone mosaic. Actual training
rectification constrains approximate color range and line orientation. Missing
regions are modeled, not claimed as observed. No reserve input."""
import cv2,numpy as np,json
from scipy.ndimage import distance_transform_edt,gaussian_filter
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'lower-plaza-visibility-native-private.npz');x,z=Q['gridX'],Q['gridZ'];lo=[x.min(),z.min()];hi=[x.max(),z.max()];res=.01
W=int(np.ceil((hi[0]-lo[0])/res))+1;H=int(np.ceil((hi[1]-lo[1])/res))+1
# local physical coordinates; simple inferred paver orientation constrained
# by dominant training rectified line direction (139 degrees).
xx,zz=np.meshgrid(np.linspace(lo[0],hi[0],W,dtype=np.float32),np.linspace(lo[1],hi[1],H,dtype=np.float32));theta=np.deg2rad(139);u=(xx-lo[0])*np.cos(theta)+(zz-lo[1])*np.sin(theta);v=-(xx-lo[0])*np.sin(theta)+(zz-lo[1])*np.cos(theta)
rng=np.random.default_rng(1990);rowH=.29;colW=.39
# Different rows offset; paver proportions and width variations approximate
# visible rectangles, not individually measured joints.
rr=np.floor(v/rowH).astype(np.int32);rmin=rr.min();ridx=rr-rmin;offset=rng.uniform(0,colW,size=ridx.max()+1);uu=u+offset[ridx];cc=np.floor(uu/colW).astype(np.int32);cmin=cc.min();ci=cc-cmin
# Randomly pair some neighbors into longer pavers, retaining irregular rows.
tileRnd=rng.random((ridx.max()+1,ci.max()+1));starts=(tileRnd>.20)|(np.arange(ci.max()+1)[None,:]%3==0);starts[:,0]=True;tileId=np.cumsum(starts,axis=1)-1
tone=rng.normal(0,.077,size=starts.shape);t=tone[ridx,tileId[ridx,ci]];warm=rng.normal(0,.026,size=starts.shape)[ridx,tileId[ridx,ci]]
du=np.minimum(uu-cc*colW,(cc+1)*colW-uu);left=uu-cc*colW;right=(cc+1)*colW-uu;left=np.where(starts[ridx,ci],left,np.inf);right=np.where(starts[ridx,np.minimum(ci+1,starts.shape[1]-1)],right,np.inf);du=np.minimum(left,right)
dv=np.minimum(v-rr*rowH,(rr+1)*rowH-v)
joint=np.minimum(du,dv);grout=np.clip((.009-joint)/.006,0,1)
bevel=np.clip(joint/.012,0,1)
# Broad source-observed color variation. Nearest fill is explicitly inferred;
# smooth low frequency retains zones without preserving people or ghost edges.
im=cv2.imread(str(O/'lower-plaza-alternate-observed-private.png'),-1).astype(np.float32)/255;valid=im[:,:,3]>.5;idx=distance_transform_edt(~valid,return_distances=False,return_indices=True)
f=im[:,:,:3][idx[0],idx[1]][:,:,::-1];broad=gaussian_filter(f,(7,7,0));median=np.median(im[:,:,:3][valid][:,::-1],axis=0);delta=np.clip(broad-median,-.10,.10)*.72
delta=cv2.resize(delta,(W,H),interpolation=cv2.INTER_LINEAR)
base=np.array([.62,.605,.595],np.float32)+delta
# Stone grain from procedural physically scaled coarse speckle and worn surface;
# normal/bump are modeled and source color is not calibrated reflectance.
noise=rng.normal(0,1,(H,W)).astype(np.float32);grain=np.clip(noise,-2.5,2.5)*.018
def field(s):
 a=rng.normal(0,1,(max(4,H//s),max(4,W//s))).astype(np.float32);return cv2.resize(a,(W,H),interpolation=cv2.INTER_CUBIC)
mottle=field(8)*.033+field(26)*.027+field(66)*.016
color=base+(t+grain+mottle)[...,None]+warm[...,None]*np.array([1.,.42,-.3])
# darker worn joints, not perfectly black; slight eased edges.
color=color*(1-.27*grout[...,None])-.025*grout[...,None];color=np.clip(color,.23,.84)
height=np.clip(.54+.22*bevel-.17*grout+grain*.85+mottle*.5,0,1)
rough=np.clip(.79+.06*mottle+.08*grout,0,1)
cv2.imwrite(str(O/'lower-plaza-pbr-base-private.png'),np.uint8(color[:,:,::-1]*255+.5))
cv2.imwrite(str(O/'lower-plaza-pbr-height-private.png'),np.uint16(height*65535+.5))
cv2.imwrite(str(O/'lower-plaza-pbr-rough-private.png'),np.uint8(rough*255+.5))
(O/'lower-plaza-pbr-public.json').write_text(json.dumps({'limits':'Inferred physical paver pattern; source rectification guides approximate joint direction and broad colors. Stone aspect, intervals, mottling, depth and unknown-area synthesis are modeled, not survey measurements. No reserve images used.','textureDimensions':[W,H],'sampleM':res,'assumedPaverWidthM':colW,'assumedPaverHeightM':rowH,'inferredJointDirectionDeg':139,'assumedGroutM':.018,'sourceConsensusAreaM2':float(valid.sum()*.05**2)},indent=2))
print('PBR atlas',W,H,flush=True)
