"""Topological/geometry consistency audit of isolated CP763 east-bay correction."""
from pathlib import Path
import json,numpy as np
O=Path(__file__).resolve().parent;d=json.load(open(O/'geometry-recovery-private/gutzlaff-signal-public.json'));r=json.load(open(O/'signal-east-annex-corrected-v1-public.json'))
old=np.load(O/'geometry-recovery-private/gutzlaff-signal-mesh.npz');new=np.load(O/'signal-east-annex-corrected-v1-private.npz')
C=np.array(d['axisXZ']);P=np.array(d['mapFootprintXZ']);L=P[2]-P[1];L/=np.linalg.norm(L);E=np.array([L[1],-L[0]])
def audit(q):
 V,F,M,G=[q[k]for k in ['vertices','triangles','material_ids','group_ids']];p=V[F];norm=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);A=np.linalg.norm(norm,axis=1)/2
 # canonical triangles ignoring winding, exact position rounded to floating precision; count inherited duplicate geometry.
 vv=np.round(p.astype(float),6);order=np.lexsort((vv[:,:,2],vv[:,:,1],vv[:,:,0]),axis=1);can=np.take_along_axis(vv,order[:,:,None],axis=1).reshape(-1,9);_,counts=np.unique(can,axis=0,return_counts=True)
 t=(p[:,:,[0,2]]-C)@E;mat0=(G==0)&(M==0)&(abs(t-3.1).max(1)<1e-4);mat4=(G==0)&(M==4)&(abs(t-2.96).max(1)<1e-4)
 # Existing generator orientation retained; record sign and min areas rather than silently reversing.
 sgn=norm[:,[0,2]]@E
 return {'triangleCount':len(F),'finite':bool(np.isfinite(V).all()),'invalidFaceIndices':int(np.sum((F<0)|(F>=len(V)))),'minTriangleAreaM2':float(A.min()),'zeroOrNegligibleAreaFaces':int(np.sum(A<1e-7)),'exactDuplicateTriangleCountIncludingInherited':int(np.maximum(0,counts-1).sum()),'eastSolidWallPlaneM2':float(A[mat0].sum()),'eastRecessedGlazingPlaneM2':float(A[mat4].sum()),'eastWallFaceNormalSignCounts':{'positiveTowardEast':int((sgn[mat0]>0).sum()),'negativeTowardWest':int((sgn[mat0]<0).sum())},'eastGlazingNormalSignCounts':{'positiveTowardEast':int((sgn[mat4]>0).sum()),'negativeTowardWest':int((sgn[mat4]<0).sum())}}
A=audit(old);B=audit(new)
# Validate every unchanged triangle in sequential prefix and suffix, including west wing and complete all shaft/porch/roof sections outside modified east block.
p0=old['vertices'][old['triangles']];p1=new['vertices'][new['triangles']];m0=old['material_ids'];m1=new['material_ids'];n=min(len(p0),len(p1));prefix=np.flatnonzero(np.any(p0[:n]!=p1[:n],axis=(1,2)) |(m0[:n]!=m1[:n]));pre=int(prefix[0])if len(prefix)else n
suf0=np.flatnonzero(np.any(p0[::-1][:n]!=p1[::-1][:n],axis=(1,2))|(m0[::-1][:n]!=m1[::-1][:n]));suf=int(suf0[0])if len(suf0)else n
# Coverage of total planar facade minus exactly four rectangular opening areas.
annex0=2.05;annex1=d['annex']['observedSouthDoorProjectedLengthM']-1.3;roof=d['annex']['roofHeightEstimateM'];wall=(annex1-annex0)*roof
oldglass=2*1.58*(2.16+2.5);newglass=2*1.58*(2.16+(r['eastUpperOpeningsNewHeightAboveGrade'][1]-r['eastUpperOpeningsNewHeightAboveGrade'][0]))
# audit material IDs preserve open holes and glazing exactly (t plane); no detached double glazing duplicate introduced.
aerr=abs(A['eastSolidWallPlaneM2']-(wall-oldglass));berr=abs(B['eastSolidWallPlaneM2']-(wall-newglass));ag=abs(A['eastRecessedGlazingPlaneM2']-oldglass);bg=abs(B['eastRecessedGlazingPlaneM2']-newglass)
rep={'old':A,'new':B,'unchangedTrianglePrefixExact':pre,'unchangedTriangleSuffixExact':suf,'changedEastBlockTriangleCountOldNew':[len(p0)-pre-suf,len(p1)-pre-suf],'openingAreaExpectedOldNew':[oldglass,newglass],'solidWallMinusExpectedAreaAbsM2OldNew':[aerr,berr],'glazingMinusExpectedAreaAbsM2OldNew':[ag,bg],'limits':'Original authored mesh has layered surfaces/open cylindrical rings and intentionally overlapping trim; cannot claim manifold or fully watertight. Compare inherited duplicate and normal signs; candidate changes only east facade generator block. Plane coverage audit verifies unchanged nominal wall outline and no holes beyond designed window openings, exact recessed pane coverage. No actual render or collider change.'}
(O/'signal-east-annex-corrected-v1-mesh-audit-public.json').write_text(json.dumps(rep,indent=2));print(rep)
