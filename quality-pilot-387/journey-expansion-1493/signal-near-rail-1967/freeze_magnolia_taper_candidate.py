"""Source-trained upper apparent width taper, fixed plan/datum. Scale only
horizontal axis perpendicular mean source ray; preserve back-depth axis,
base/roof elevation and existing material UV semantics. No center shift.
This is a source-qualified inferred shape trial, not surveyed architecture."""
import json,numpy as np,hashlib
from pathlib import Path
P=Path.cwd();D=json.load((P/'magnolia-native-exact-mesh-material-private.json').open());V=np.array(D['vertices']);M=json.load((P/'magnolia-manual-train-width-profile-private.json').open());C={q['row']:q for q in json.load((P/'magnolia-train-cameras-private.json').open())};B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);center=np.array(json.load((P/'magnolia-public-map-native-private.json').open())['footprintNativeXY'])[:-1].mean(0);z0=float(V[:,2].min());z1=float(V[:,2].max());dir=np.mean([center-(B@np.array(C[r['row']]['cameraLocalM']))[:2]for r in M['views']],axis=0);dir/=np.linalg.norm(dir);u=np.array([dir[1],-dir[0]]);# immutable training median width, monotonic scale bounded to existing footprint
p={a['zM']:a['medianWidthRatio']for a in M['profile']};profile=[[z0,1.],[210.,1.],[240.,min(1.,p[240])],[270.,min(p[240],p[270])],[300.,min(p[270],p[300])],[z1,min(p[300],p[310])]];Q=[]
base=V[np.isclose(V[:,2],z0),:2];base=np.unique(base,axis=0)
for z,scale in profile:
 xy=base+(scale-1)*((base-center)@u)[:,None]*u;Q.extend(np.c_[xy,np.full(len(xy),z)].tolist())
gate=dict(heldRows=[33,53,72,95,117,132],minimumEligibleViews=4,minLevelsPerView=4,minImprovedViews=4,minMeanUpperWidthMaeReduction=.25,maxLowerMeanWidthRegressionPx=2.,maxMedianCenterResidualRegressionPx=1.)
report=dict(centerXY=center.tolist(),sourceWidthAxis=u.tolist(),unchangedDepthAxis=dir.tolist(),profile=profile,silhouetteVertices=Q,gate=gate,limits='Inferred single-horizontal-axis taper from actual broad source widths, preserving exact base footprint, height and unchanged depth axis; no center shift or full surveyed architecture, unobserved azimuths uncertain. No mesh or actual render yet.');(P/'magnolia-frozen-taper-candidate-private.json').write_text(json.dumps(report,indent=2));print('profile',profile,'vertices',len(Q));print(hashlib.sha256((P/'magnolia-frozen-taper-candidate-private.json').read_bytes()).hexdigest())
