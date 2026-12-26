"""Short physical deck connection from old east mesh edge to independently
source-aligned OSM bank rail. Exactly bounded observed 7.77m segment,
not a certified public walkway. Uncertain grade supported only by old deck
and fitted curb height; photometric plane sweep was inconclusive.
"""
from pathlib import Path
import numpy as np,json
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-outer-deck-1690';O.mkdir(exist_ok=True)
r=json.load(open(J/'signal-east-bank-railing-candidate/signal-east-bank-rail-public.json'));path=np.array(r['supportedRailPathXZ']);R0,R1=path[0],path[-1];d=(R1-R0)/np.linalg.norm(R1-R0);n=np.array(r['inwardNormalXZ']);assert np.dot(n,d)<1e-5
G=np.load(J/'west-full-ground-hires-1573/full-west-ground-mesh-private.npz');V=G['V'].reshape(len(G['stations']),len(G['lateral']),3);s=G['stations'];old=V[(s>226)&(s<248),0];a=old[:-1];b=old[1:];seg=b[:,[0,2]]-a[:,[0,2]]
cross=lambda a,b:a[...,0]*b[...,1]-a[...,1]*b[...,0]
rows=[];length=np.linalg.norm(R1-R0)
for t in np.linspace(0,1,81):
 R=R0+t*(R1-R0);q=a[:,[0,2]]-R;den=cross(n,seg);ok=abs(den)>1e-6;D=np.divide(cross(q,seg),den,out=np.ones_like(den)*-100,where=ok);u=np.divide(cross(q,n),den,out=np.ones_like(den)*-100,where=ok);m=(D>-1)&(D<12)&(u>=0)&(u<=1);ix=np.flatnonzero(m)
 if not len(ix):continue
 i=ix[np.argmin(abs(D[ix]))];p=a[i]+u[i]*(b[i]-a[i]);outer=R-.15*n;# bound by OSM bank, rail 15cm inland
 if D[i]+.15<=.02:continue
 rows.append((t,p,[outer[0],r['curbFootY'],outer[1]],R,D[i]))
assert len(rows)>20
V=[];F=[];M=[]
# Several longitudinal strips, exactly connecting seam and rail-side grade;
# use inferred fixed deck grade between these boundaries.
for t,p,q,R,gap in rows:
 p=np.asarray(p);q=np.asarray(q)
 for z in np.linspace(0,1,5):V.append((p*(1-z)+q*z).tolist())
for k in range(len(rows)-1):
 for j in range(4):
  a0=5*k+j;b0=a0+1;c0=a0+6;d0=a0+5;F.extend([(a0,d0,c0),(a0,c0,b0)]);M.extend([0,0])
# Explicit short vertical seawall backing to current physical water datum.
# If a lower water datum is independently validated, renderer may extend its
# height; no extrapolation outside this 7.77m local candidate.
for k in range(len(rows)-1):
 a0=np.asarray(rows[k][2]);b0=np.asarray(rows[k+1][2]);z0=a0.copy();z1=b0.copy();z0[1]=z1[1]=-5.56;j=len(V);V.extend([a0.tolist(),b0.tolist(),z1.tolist(),z0.tolist()]);F.extend([(j,j+1,j+2),(j,j+2,j+3)]);M.extend([1,1])
V=np.array(V,np.float32);F=np.array(F,np.int32);M=np.array(M,np.int32);A=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)*.5;assert A.min()>1e-8
np.savez_compressed(O/'outer-deck-visual-candidate-private.npz',V=V,F=F,M=M,UV=V[F][:,:,[0,2]]/4.8)
rep={'sourceRailPathXZ':path.tolist(),'oldGroundMeshSource':'1573 full-west-ground-mesh-private.npz','sourceRailCandidate':r['sourceShoreline'],'stripLengthM':float((rows[-1][0]-rows[0][0])*length),'newPhysicallyModeledTopAreaM2':float(A[M==0].sum()),'maximumExtensionM':float(max(q[4]+.15 for q in rows)),'curbSideY':r['curbFootY'],'oldSeamYRange':[float(min(q[1][1]for q in rows)),float(max(q[1][1]for q in rows))],'triangles':len(F),'oldEdgePointsXYZ':[q[1].tolist()for q in rows],'newEdgePointsXYZ':[q[2]for q in rows],'limits':'Mapped short local visual extension to independently source-fit bank rail; old seam fixed, bank-side curb elevation source-fit, intermediate floor grade inferred. Source photometric height sweep was inconclusive. No public-route expansion, navigation/safety approval, or precise surveyed dimensions. Vertical backing reaches prior modeled water datum only.'};(O/'outer-deck-visual-candidate-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if not k.endswith('PointsXYZ')})
