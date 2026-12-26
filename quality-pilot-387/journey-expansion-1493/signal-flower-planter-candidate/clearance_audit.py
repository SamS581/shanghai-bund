import numpy as np,json
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
r=json.load(open(O/'signal-flower-row-geometry-v1-public.json'));q=np.array([row['shellCenterXZ']for row in r['moduleRows']])
d=(q[-1]-q[0]);d/=np.linalg.norm(d);n=np.array([-d[1],d[0]])
# footprint conservative (include a .10m shell/leaf overhang)
polys=[]
for row,c in zip(r['moduleRows'],q):
 L=row['boxLengthM']+.20;W=row['boxWidthM']+.20;polys.append(np.array([c+d*s+n*t for s,t in [(-L/2,-W/2),(L/2,-W/2),(L/2,W/2),(-L/2,W/2)]]))
def distance(points,route):
 a,b=route[:-1],route[1:];dr=b-a;ok=np.sum(dr*dr,axis=1)>1e-9;a=a[ok];dr=dr[ok]
 ans=[]
 for t in points:
  u=np.clip(np.sum((t-a)*dr,axis=1)/np.sum(dr*dr,axis=1),0,1);ans.append(np.linalg.norm(t-(a+dr*u[:,None]),axis=1).min())
 return float(min(ans))
# actual refined upper capture trajectory: independent of map route, not certified centerline. 
C=np.load(P/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];path=C[50:75][:,[0,2]]
stairs=json.load(open(P/'signal-tower-landward-stair-prototype-1571/report.json'));o=np.array(stairs['frameOriginXYZ'])[[0,2]];ax=np.array(stairs['longitudinalDirectionXZ']);nn=np.array(stairs['landwardDirectionXZ']);s=np.array(stairs['openingLocalS_T']);foot=o+s[:,0,None]*ax+s[:,1,None]*nn
foot=np.vstack([foot,foot[0]])
walk=np.array(json.load(open(P/'journey-contract-1496-public.json'))['routeGeometry'][0]['polylineXZ'])
out={'conservativeFootprintExtraWidthAndLengthM':.20,'minDistanceToActualCalibratedCameraPathXZ':min(distance(poly,path)for poly in polys),'minDistanceToSourceConstrainedStairOpeningBoundaryXZ':min(distance(poly,foot)for poly in polys),'minDistanceToMappedWalkCenterlineXZ':min(distance(poly,walk)for poly in polys),'limits':'Planar distances to source camera trajectory and previously modeled upper stair opening, not actual walking collision envelope. Lower street access and traffic gaps not certified. Footprints enlarged by0.1m each side for bloom/trim overhang.'}
(O/'planter-clearance-audit-public.json').write_text(json.dumps(out,indent=2));print(out)
