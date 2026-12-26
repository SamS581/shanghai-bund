from crop_context import *
import crop_context as cc
from scipy.optimize import least_squares
cc.F=1100;target=[176.,-5.1,518.2]
r=json.load(open(O/'planter-row-fit-private.json'));p=np.array(r['flowerCenterXYZ']);u=unit((p[1]-p[0])[[0,2]]);n=np.array([-u[1],u[0]]);base=json.load(open(O/'planter-bottom-fit-private.json'))['whiteShellBottomCandidateXYZ'][0][1]
# BBox of last white shell, excluding red blossoms and black low base. Body corners blur/intersect neighboring module; approximate.
bbox={58:[587,341,647,374],59:[572,340,626,373],60:[570,340,617,367],61:[559,344,610,369]}
hold={63:[548,349,587,369],64:[527,348,563,370]}
def box(q):
 L,W,h,along,lat=q;center=p[0][[0,2]]+u*along+n*lat;out=[]
 for y,sc in [(base,.83),(base+h,1.)]:
  for i,j in [(1,1),(1,-1),(-1,-1),(-1,1)]:
   a=center+(u*L*i+n*W*j)*sc/2;out.append([a[0],y,a[1]])
 return np.array(out)
def bounds(q,i):
 qq=np.array([project(C[i],v,target)for v in box(q)]);return np.r_[qq.min(0),qq.max(0)]
def residual(q,obs):return np.concatenate([bounds(q,i)-b for i,b in obs.items()])
q=least_squares(lambda q:residual(q,bbox),[1.15,.9,.54,0.,0.],bounds=([.75,.65,.34,-.35,-.35],[1.35,1.15,.70,.35,.35]),loss='soft_l1',f_scale=2.).x
print(q,'train',residual(q,bbox),'hold',residual(q,hold));r={'parametersLengthWidthHeightAlongLat':q.tolist(),'medianAbsBBoxEdgePx':float(np.median(abs(residual(q,bbox)))),'holdoutMedianAbsBBoxPx':float(np.median(abs(residual(q,hold)))),'limits':'Terminal white shell silhouette fit with tapered base prior .83; exact corners partly occluded by neighboring identical planter. Bounds may be weakly identified; near/far color edges approximate.'}
(O/'terminal-box-fit-private.json').write_text(json.dumps(r,indent=2))
