"""Fit a bounded podium+upper volume INSIDE mapped rectangular footprint
1561003242, using seven frozen training source sky/building contradictions
and sparse stereo support. No reserve photo used in optimization. Candidate
mask is subset of original nearest object export, not actual scene change."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import differential_evolution
from scipy.spatial import ConvexHull
from PIL import Image,ImageDraw
p=Path(__file__).resolve().parent/'north-context-1016';d=p/'geometry-audit-1061';G=json.load(open(p/'actual-north-context-1029-private.json'));id=next(i for i,q in enumerate(G) if '1561003242' in q['object'])
q=G[id];v=np.asarray(q['V']);corners=v[:2,[0,2]]
# Known four planar rectangular original footprint corners in winding order.
origin=v[0,[0,2]];A=v[1,[0,2]]-origin;B=v[5,[0,2]]-v[4,[0,2]] # v5 = opposite corner through long edge from v4
# A short, B long, basis in meters; candidate spans strict subset.
assert abs(np.dot(A,B)/np.linalg.norm(A)/np.linalg.norm(B))<.05
basis=np.stack([A,B],axis=1);inv=np.linalg.inv(basis)
P=np.load(p.parent/'north-city-native-1023/world-points-1023-private.npz')['points'];uv=(P[:,[0,2]]-origin)@inv.T;sel=((uv>=0)&(uv<=1)).all(1)&(P[:,1]>45)&(P[:,1]<=106.3);pts=P[sel];ptsUV=uv[sel]
V=[q for q in json.load(open(p/'views-1016-private.json')) if q['role']=='train'];cases=[]
for v0 in V:
 f=np.load(d/(v0['name']+'-raster-1061-private.npz'));m=f['ids']==id;y,x=np.where(m);lo=np.array([max(0,x.min()-2),max(0,y.min()-2)]);hi=np.array([min(m.shape[1],x.max()+3),min(m.shape[0],y.max()+3)])
 a=m[lo[1]:hi[1],lo[0]:hi[0]];sky=f['sky'][lo[1]:hi[1],lo[0]:hi[0]]&a;build=f['building'][lo[1]:hi[1],lo[0]:hi[0]]&a;cases.append((v0,lo,hi,sky,build))
def box(u0,u1,v0,v1,y0,y1):
 xz=origin+np.array([[u0,v0],[u1,v0],[u1,v1],[u0,v1]])@basis.T
 return np.r_[np.c_[xz[:,0],np.full(4,y0),xz[:,1]],np.c_[xz[:,0],np.full(4,y1),xz[:,1]]]
def geom(s):
 low,top,uc,uw,vc,vw=s
 a0=max(0,uc-uw/2);a1=min(1,uc+uw/2);b0=max(0,vc-vw/2);b1=min(1,vc+vw/2)
 return box(0,1,0,1,-3.4,low),box(a0,a1,b0,b1,low,top),(a0,a1,b0,b1)
def proj(P,q):
 a=(P-q['C'])@np.asarray(q['R']).T;uv=a[:,:2]/a[:,2:]*q['F']+np.asarray(q['shape'][::-1])/2
 return uv[ConvexHull(uv).vertices]
def score(s,detail=False):
 low,top,*_=s
 if top<low+15:return 5. if not detail else None
 v0,v1,uv=geom(s);rows=[]
 for q,lo,hi,sky,build in cases:
  im=Image.new('L',tuple((hi-lo).tolist()));dr=ImageDraw.Draw(im)
  for v in (v0,v1):dr.polygon([tuple(a-lo) for a in proj(v,q)],fill=1)
  m=np.asarray(im)>0;bad=int((sky&m).sum());lost=int((build&~m).sum());rows.append({'case':q['name'],'baseSkyFalse':int(sky.sum()),'candidateSkyFalse':bad,'baseCoveredBuilding':int(build.sum()),'lostBuilding':lost})
 sky0=sum(q['baseSkyFalse'] for q in rows);sky1=sum(q['candidateSkyFalse'] for q in rows);buildingCount=sum(q['baseCoveredBuilding'] for q in rows);loss=sum(q['lostBuilding'] for q in rows)
 # High points are sparse and not object-identity-proven. Penalize large
 # inconsistency, not an exact hard constraint; low podium is supported.
 a0,a1,b0,b1=uv;within=(pts[:,1]<=low+3)|((ptsUV[:,0]>=a0-.04)&(ptsUV[:,0]<=a1+.04)&(ptsUV[:,1]>=b0-.04)&(ptsUV[:,1]<=b1+.04)&(pts[:,1]<=top+4))
 frac=float(within.mean()) if len(within) else 0
 worst=max(q['lostBuilding']/max(1,q['baseCoveredBuilding']) for q in rows)
 val=sky1/max(1,sky0)+1.55*loss/max(1,sky0)+.20*(1-frac)+.6*max(0,worst-.15)
 return (val,rows,frac) if detail else val
bounds=[(28,75),(82,106.3),(.12,.88),(.25,1),(.12,.88),(.25,1)]
res=differential_evolution(score,bounds,popsize=7,maxiter=48,seed=1062,tol=.005,polish=False)
val,rows,frac=score(res.x,True);v0,v1,uv=geom(res.x);sky0=sum(q['baseSkyFalse'] for q in rows);sky1=sum(q['candidateSkyFalse'] for q in rows);buildingCount=sum(q['baseCoveredBuilding'] for q in rows);loss=sum(q['lostBuilding'] for q in rows)
report={'object':q['object'],'originalFootprintOriginXZ':origin.tolist(),'axisU':A.tolist(),'axisV':B.tolist(),'candidatePodiumTopM':float(res.x[0]),'candidateTowerTopM':float(res.x[1]),'upperExtentUV':list(uv),'trainingSkyFalseBase':sky0,'trainingSkyFalseCandidate':sky1,'trainingCoveredBuildingPixels':buildingCount,'trainingLostBuildingPixels':loss,'sparseHighPointSupportCount':len(pts),'sparseHighPointWithinCandidateApproxFraction':frac,'rows':rows,'limits':'Frozen training-only within original footprint two-volume silhouette hypothesis. Geometry identity and sparse depth uncertain; conservative lost-building penalty. No reserve validation or actual render yet.'}
(d/'podium-tower-1062-public.json').write_text(json.dumps(report,indent=2));(d/'podium-tower-1062-geometry-private.json').write_text(json.dumps({'podium':v0.tolist(),'tower':v1.tolist()}));print(report,flush=True)
# Training proof showing actual image and candidate outline.
W,H=900,640;grid=Image.new('RGB',(1800,4*665),'#222')
for i,(q,*_) in enumerate(cases):
 im=Image.open(p/(q['name']+'-private.png')).convert('RGB');dr=ImageDraw.Draw(im)
 for v,col in [(v0,'orange'),(v1,'cyan')]:
  a=proj(v,q);dr.line([tuple(x) for x in np.vstack([a,a[0]])],fill=col,width=2)
 dr.text((5,5),q['name']+' podium orange / upper cyan',fill='white',stroke_width=2,stroke_fill='black');grid.paste(im,(i%2*900,i//2*665))
grid.save(d/'podium-tower-1062-training-private.jpg',quality=92)
