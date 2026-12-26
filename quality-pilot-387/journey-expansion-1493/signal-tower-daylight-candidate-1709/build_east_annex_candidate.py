"""Rebuild CP763 mesh exactly from recovered original generator; alter only east annex upper/lower bay position.
No scene changes; unchanged shaft, west wall, porch and roof. Data-only variant.
"""
from pathlib import Path
import json,numpy as np,math
from collections import Counter
O=Path(__file__).resolve().parent;R=O/'geometry-recovery-private';report=json.load(open(R/'gutzlaff-signal-public.json'))
code=(R/'build_gutzlaff.py').read_text();body=code[code.index('V=[];Fa=[];M=[];grp=[];g=0'):code.index("np.savez_compressed(D/'gutzlaff-signal-mesh.npz'")]
# Fixed recovered physical geometry; original training measurements not refit.
def context():
 p=np.array(report['mapFootprintXZ']);C=np.array(report['axisXZ']);D1=p[2]-p[1];D1/=np.linalg.norm(D1);E=np.array([D1[1],-D1[0]]);G=report['streetGradeApproxY'];measure=report['measuredFeatures'];Y={k:v['xyz'][1]-G for k,v in measure.items()}
 return dict(np=np,math=math,p=p,C=C,D1=D1,E=E,G=G,measure=measure,Y=Y,unit=lambda x:x/np.linalg.norm(x))
def run(body):
 g=context();exec(body,g);return g
baseline=run(body);old=np.load(R/'gutzlaff-signal-mesh.npz')
exact={k:np.array_equal(baseline[vk],old[k])for k,vk in [('vertices','v'),('triangles','f'),('material_ids','m'),('group_ids','groups')]}
print('Baseline exact reproduced buffers:',exact)
if not all(exact.values()):
 print('Recovered generator mismatch: reject replacement generation');raise SystemExit(2)
# Predeclared independent train-derived center positions. Same nominal width and panel recess, retain lower actual shape inference, move only column alignment.
train=json.load(open(O/'2026-east-annex-upper-triangulation-public.json'))['points'];newS=[float(np.mean([train[f'{n}Top']['observedSTH'][0],train[f'{n}Bottom']['observedSTH'][0]]))for n in ['north','south']]
top=float(np.mean([train[f'{n}Top']['observedSTH'][2]for n in ['north','south']]));bottom=float(np.mean([train[f'{n}Bottom']['observedSTH'][2]for n in ['north','south']]))
needle="winS=[annex0+(annex1-annex0)*f for f in (.26,.70)]\nfor sgn in (-1,1):\n opens=[(s-.79,s+.79,y,y+hh)for s in winS for y,hh in [(1.02,2.16),(4.68,2.50)]]"
assert needle in body
modified=body.replace(needle,f"oldWinS=[annex0+(annex1-annex0)*f for f in (.26,.70)]\nfor sgn in (-1,1):\n winS=oldWinS if sgn==-1 else {newS!r}\n bands0=[(1.02,2.16),(4.68,2.50)] if sgn==-1 else [(1.02,2.16),({bottom!r},{top-bottom!r})]\n opens=[(s-.79,s+.79,y,y+hh)for s in winS for y,hh in bands0]")
cand=run(modified);v,f,m,g=[cand[k]for k in ('v','f','m','groups')]
# Verify unaffected g1/g2 triangle vertex-coordinate buffers exactly unchanged despite face index shift.
unchanged={}
for k in (1,2):
 a0=old['vertices'][old['triangles'][old['group_ids']==k]];a1=v[f[g==k]]
 unchanged[str(k)]={'oldTriangles':len(a0),'newTriangles':len(a1),'exactGeometry':np.array_equal(a0,a1),'exactMaterials':np.array_equal(old['material_ids'][old['group_ids']==k],m[g==k])}
 assert unchanged[str(k)]['exactGeometry'] and unchanged[str(k)]['exactMaterials']
# West side negative T triangles: compare their geometric multiset, candidate must preserve.
C=np.array(report['axisXZ']);P=np.array(report['mapFootprintXZ']);D1=P[2]-P[1];D1/=np.linalg.norm(D1);E=np.array([D1[1],-D1[0]])
def west(v,f,m,g):
 p=v[f];center=p.mean(1);t=(center[:,[0,2]]-C)@E;use=(g==0)&(t<-.1);return p[use],m[use]
p0,m0=west(old['vertices'],old['triangles'],old['material_ids'],old['group_ids']);p1,m1=west(v,f,m,g)
assert np.array_equal(p0,p1) and np.array_equal(m0,m1)
np.savez_compressed(O/'signal-east-annex-corrected-v1-private.npz',vertices=v,triangles=f,material_ids=m,group_ids=g)
rep={'name':'East annex corrected bay arrangement physical candidate','originalMeshSHARecoveryVerified':True,'originalExactRebuildBuffers':exact,'eastWindowCentersST':[[s,2.96]for s in newS],'eastUpperOpeningsNewHeightAboveGrade':[bottom,top],'eastLowerWindowCentersUseSameColumn':True,'eastLowerHeightsUnchanged':[1.02,3.18],'widthMUnchanged':1.58,'newEastCenterPilasterS':float(np.mean(newS)),'unchangedWestSubsetTrianglesExact':len(p0),'unchangedShaftAndDrum':unchanged,'originalTriangleCount':len(old['triangles']),'candidateTriangleCount':len(f),'materialLabelsUnchanged':report['materialNames'],'independentReserveDiagnostics':json.load(open(O/'2026-upper-annex-independent-reserves-public.json')),'format':'vertices local XYZ (Blender X,-Z,Y), triangles, material_ids, group_ids matching CP763 original. Use existing named imported materials, replace prior object mesh only; no other scene or navigation changes.','limits':'East upper opening center correction supported by 2026 training triangulation and independent 14-point reserve. Lower columns visually align but lower opening geometry remains approximate; same width and nominal panel recess. East pilaster and arches move with bay arrangement, not individually triangulated, preserve wall width/extent & roof. West, porch, drum and shaft not changed. Actual rendered visual check required.'}
(O/'signal-east-annex-corrected-v1-public.json').write_text(json.dumps(rep,indent=2));print(rep['candidateTriangleCount'],rep['eastWindowCentersST'],rep['eastUpperOpeningsNewHeightAboveGrade'],rep['unchangedWestSubsetTrianglesExact'])
