"""Create fixed, local planar photographic surface cells from piecewise measured depth.
Unlike screen-oriented sprites, each cell's fixed world coordinates follow the
estimated local inverse-depth plane. Overlap is sub-pixel and only repairs
raster cracks at discontinuities; provenance stays explicit.
"""
import numpy as np,json,cv2,sys
from dense_signal_east_planesweep_1958 import O,C,F,W,H,cx,cy,A
ref=int(sys.argv[1]);d=np.load(O/f'east-native-piecewise{ref}-private.npz');p=d['position'];uv=d['uv'];z=(p-C[ref])@A[2]
u=np.rint(uv[:,0]*W-.5).astype(int);v=np.rint((1-uv[:,1])*H-.5).astype(int)
Z=np.zeros((H,W),np.float32);Z[v,u]=z
# Central / one-sided inverse-depth derivatives between neighbouring compatible samples.
T=np.where(Z>0,1/np.maximum(Z,1),0)
def gradient(dx,dy):
 p=np.roll(T,(dy,dx),(0,1));q=np.roll(T,(-dy,-dx),(0,1))
 # do not extend a foreground depth gradient across a building boundary
 goodp=(p>0)&(np.abs(p-T)<np.maximum(T*.045,1e-8));goodq=(q>0)&(np.abs(q-T)<np.maximum(T*.045,1e-8))
 return np.where(goodp&goodq,(q-p)/2,np.where(goodq,q-T,np.where(goodp,T-p,0)))
gx=gradient(1,0)[v,u];gy=gradient(0,1)[v,u]
# A 1-pixel fixed planar cell; overlap 0.20 px to close raster cracks. All colours
# sampled from its regular UV footprint, no camera-dependent alpha or hiding.
corners=np.array([[-.60,-.60],[.60,-.60],[.60,.60],[-.60,.60]],np.float32)
X=u[:,None]+.5+corners[None,:,0];Y=v[:,None]+.5+corners[None,:,1];inv=1/z[:,None]+gx[:,None]*corners[None,:,0]+gy[:,None]*corners[None,:,1]
zz=1/np.maximum(inv,1/2100.)
pts=np.stack([(X-cx)*zz/F,(Y-cy)*zz/F,zz],axis=-1)@A+C[ref];tex=np.stack([X/W,1-Y/H],axis=-1)
faces=np.arange(len(z)*4,dtype=np.int32).reshape(-1,4)
np.savez_compressed(O/f'east-native-fixed-cells{ref}-private.npz',position=pts.reshape(-1,3).astype('float32'),uv=tex.reshape(-1,2).astype('float32'),quads=faces,observed=d['observed'],supported=d['supported'])
rep={'fixedCells':len(z),'vertices':len(z)*4,'measuredAnchorCells':int(d['observed'].sum()),'independentlySupportedAnchorCells':int(d['supported'].sum()),'pixelCellOverlap':.20,'limits':'Fixed world-space planar cell per accepted/inferred pixel. Plane orientation derived from local compatible depth gradient; small overlap closes cracks, but missing silhouettes and disocclusions remain possible.'}
(O/f'east-native-fixed-cells{ref}-public.json').write_text(json.dumps(rep,indent=2));print(rep)
