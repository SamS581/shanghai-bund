"""Move the existing striped rectangular annex front to its three-training
survey-derived approximate vertical plane. Preserve the tower/cylinder and
existing dimensional brick, frame, recessed glass, trim geometry. Local
ribbon transition into untouched sides; vertical corrections anchored by
source window corners and pediment apices. No reserve-derived fitting."""
import bpy,numpy as np,json,sys,os
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-striped-annex-native-atlas-plane-private.npz');center,U,N=Q['centerXZ'],Q['uDirection'],Q['normal'];o=bpy.data.objects['1651 Signal Tower source-constrained'];m=o.data;mat=np.array(o.matrix_world,float);inv=np.linalg.inv(mat);co=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('co',co);local=co.reshape(-1,3);W=local@mat[:3,:3].T+mat[:3,3];P=W[:,[0,2,1]];P[:,2]*=-1;u=(P[:,[0,2]]-center)@U;d=(P[:,[0,2]]-center)@N;y=P[:,1]
# Fit current actual stripe plane, not a hard-coded world coordinate. Select
# broad rectangular front-facing stripe group from audit based on normals.
a=json.loads((R/'northern-striped-annex-mesh-audit-private.json').read_text());q=[p for p in a if 'red-brown ceramic brick band' in p['material'] and abs(p['normalDotSourcePlane'])>.82 and -6.4<.5*(p['u0']+p['u1'])<3.1 and .2<p['medianPlaneDistanceM']<1.5]
xx=np.array([.5*(r['u0']+r['u1'])for r in q]);dd=np.array([r['medianPlaneDistanceM']for r in q]);ww=np.sqrt(np.array([r['area']for r in q]));fit=np.linalg.lstsq(np.c_[xx,np.ones(len(xx))]*ww[:,None],dd*ww,rcond=None)[0];offset=fit[0]*u+fit[1];assert .4<fit[1]<1.2 and abs(fit[0])<.2
smooth=lambda x:(lambda z:z*z*(3-2*z))(np.clip(x,0,1))
# Full correction on actual rectangular wall. Smooth around side/cylinder/back
# boundaries; do not move vertices on opposite or curved deep walls.
weight=smooth((u+7.0)/.55)*smooth((3.85-u)/.65)*smooth((d+.45)/.60)*smooth((2.0-d)/.45)*smooth((5.0-y)/.7)
delta=-offset*weight
P[:,[0,2]]+=delta[:,None]*N
# Heights relative known existing model geometry and actual source features:
# lower window top, upper window bottom/top, cornice edge, pediment apex.
old=np.array([-5.56,-4.54,-2.38,-1.08,1.54185,3.17558,3.8168,4.7]);new=np.array([-5.56,-4.54,-2.697,-1.238,1.675,3.632,4.34,4.7]);dy=np.interp(y,old,new)-y;P[:,1]+=dy*weight
change=(np.abs(delta)>.005)|(np.abs(dy*weight)>.005);assert change.sum()>300
Wnew=P[:,[0,2,1]];Wnew[:,1]*=-1;L=(Wnew@inv[:3,:3].T+inv[:3,3]).astype(np.float32);local[change]=L[change];m.vertices.foreach_set('co',local.ravel());m.update()
mode=sys.argv[-1];rep={'limits':'Source-trained vertical plane and manual source window/roof corner measurements; existing dimensional mesh local ribbon deformation, no reserve fitting. Cylinder and side/back tapered away; unseen transitions inferred.','stripePlaneFitRecords':len(q),'currentStripePlaneOffsetAtCenterM':float(fit[1]),'currentStripePlaneSlope':float(fit[0]),'changedVertices':int(change.sum()),'originalMeshVertices':len(m.vertices),'maximumNormalCorrectionM':float(np.max(np.abs(delta))),'maximumVerticalCorrectionM':float(np.max(np.abs(dy*weight)))}
(R/f'northern-striped-annex-geometry-{mode}-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
if os.environ.get('BUND_NO_GEOMETRY_INTERMEDIATE')!='1':bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-striped-annex-geometry-2003-trial.blend'),compress=False)
