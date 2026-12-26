"""Source-datum level continuity hypotheses, architect-confirmed stepped branch.
Unselected separate local meshes; no guard removal, no unsupported foundation,
no changes to prior engineering-profile candidate.
"""
from pathlib import Path
import json, math, numpy as np
OUT=Path(__file__).resolve().parent
BR=OUT.parent
src=(BR/'build.py').read_text().split('# Actual mapped OSM chain')[0]
__file_saved=__file__;__file__=str(BR/'build.py')
exec(compile(src,'mesh_and_map_definitions','exec'))
__file__=__file_saved;OUT=Path(__file__).resolve().parent;BR=OUT.parent
E=BR/'engineering-profile-variant';a=np.load(E/'centerline-private-reference.npz')
# Published 48m branch, relative endpoint 5.37-9.60m, verified mapped length.
# Architect explicitly describes a stepped pedestrian walkway outside north spiral.
# Actual step count and distribution NOT known; 28 broad risers used provisionally.
rp,nn,t=way('964420084');L=cumulative(rp)[-1];rise=9.60-5.37
y0=BASE+5.37-4.54;y1=BASE+9.60-4.54
levels=28;breaks=np.linspace(0,L,levels+1)
station,q=sample(rp,.15,insert=breaks);q=smooth(q,2);normal,tan=perp(q)
m=Mesh();w=2.7
# Continuous closed structural volume under stepped upper surface: each step
# is a separately closed slab with exact common end cross-section (no cracks).
# A linear underside follows the endpoint grade. Steps are discontinuous in Y.
# Use local smooth line; preserve endpoints exactly.
for i in range(levels):
 ix=np.where((station>=breaks[i]-1e-8)&(station<=breaks[i+1]+1e-8))[0]
 P=q[ix];n=normal[ix]
 h=np.full(len(ix), y0+rise*i/(levels-1))
 left=P-n*w/2;right=P+n*w/2
 underside=y0+(station[ix]/L)*rise-.62
 vv=np.stack([left,right,right,left],axis=1)
 Y=np.stack([h,h,underside,underside],axis=1)
 v=np.stack([vv[:,:,0],Y,vv[:,:,1]],axis=-1).reshape(-1,3)
 faces=[(3,2,1,0)];mats=[2]
 for j in range(len(ix)-1):
  k=j*4
  for a0 in range(4):
   b=(a0+1)%4; faces.append((k+a0,k+b,k+b+4,k+a0+4));mats.append(11 if a0==0 else 5 if a0==2 else 2)
 k=(len(ix)-1)*4;faces.append((k,k+1,k+2,k+3));mats.append(2)
 m.add(v,faces,mats,f'candidate broad stepped footpath level {i}')
# Railing nominally follows mean stair pitch rather than stepping each rail top.
# Factual light-green/silver guard finish but exact dimensions inferred.
hlinear=y0+(station/L)*rise
m.rails(q,hlinear,normal,np.full(len(q),w),'stepped approach provisional edge rails')
stairsstats=m.save(OUT/'north-48m-stepped-source-constrained-unselected.npz')
np.savez_compressed(OUT/'north-48m-stepped-centerline.npz',station=station,xz=q,linearRailY=hlinear,stepBreaks=breaks,stepTopY=y0+rise*np.arange(levels)/(levels-1),widthM=w)
# Alternative asymmetrical MAIN envelope: OSM line likely bicycle lane
# rather than geometric centerline. Existing published cycle width is 3m.
# A 1.55m outside reach permits 2.7m walking branch, central side +norm.
# Actual lane offset and divider not measured. This is an envelope test only.
pm=a['xz'];hm=a['Y'];wm=a['width'];sm=a['station'];nm,_=perp(pm)
dist=np.linalg.norm(q[:,None,:]-pm[None,:,:],axis=-1)
side=np.sum((q[:,None,:]-pm[None,:,:])*nm[None,:,:],axis=-1)
dy=np.abs(hlinear[:,None]-hm[None,:])
prior=(dist<(w+wm[None,:])/2)&(dy<2.5)
hypot=(dist<(w/2+np.where(side<0,1.55,wm[None,:]-1.55)))&(dy<2.5)
# Roof-platform connection: three tagged ways, same mapped graph nodes.
# Architectural narrative: route goes across/atop roof of Fudu Greenbelt
# underground parking, C-shaped cantilever extends 9m; engineering datum 9.60.
# This supports a roof-level plateau hypothesis, NOT proof of flat as-built grade.
# Render only separate narrow route strip, no invented roof enclosure or guard cut.
P,sec=chain(['964420082','964420086','964420085'][::-1])
# chain(): first orientation 085 from bottom stair top toward main matches OSM
assert np.linalg.norm(P[0]-N[nn[-1]])<1e-6
rs,rq=sample(P,.25);rq=smooth(rq,1);rn,_=perp(rq)
assert abs(rs[-1]-94.17694512557603)<1e-5
# Main edge stops strip early: no overlapping top surfaces or unverified guard opening.
# Use exact candidate entry boundary, preserve mapped underlying line in centerline.
dd=[] 
for x in rq:
 d,i,f,st=closest_path(x,pm,sm);dd.append([d,st,float(np.interp(st,sm,wm)/2)])
dd=np.array(dd)
# Stop route surface ~0.75m outside existing guard; only actual opening can join.
cross=np.flatnonzero((dd[:,0]<dd[:,2]+.75)&(rs>rs[-1]-12))
ix=int(cross[0]-1) if len(cross) else len(rs)-1
rrq=rq[:ix+1];rrs=rs[:ix+1];rrn=rn[:ix+1]
roofm=Mesh();rh=np.full(len(rrq),y1)
# Nominal 2.0m walkway width; mapped width absent; actual route surface may be wider.
roofm.strip(rrq,rh,rrn,-1.,1.,.22,1,'provisional same-datum roof walkway strip only')
roofstats=roofm.save(OUT/'roof-94m-level-hypothesis-unselected.npz')
np.savez_compressed(OUT/'roof-94m-level-hypothesis-centerline.npz',station=rs,xz=rq,provisionalY=np.full(len(rs),y1),meshEndStation=rrs[-1],widthM=2.)
# Verify endpoint match, hypothetical plan lengths, no route promoted.
report=dict(status='source-constrained local stepped route and nominal roof-plane hypothesis, unselected and NOT a verified continuous passage',
 sources=[
 {'url':'https://www.archiposition.com/items/20220919022057','claim':'built-architect description identifies separate stepped north pedestrian walkway and Fudu Greenbelt parking rooftop platform; roof C-form 9m cantilever, exact local steps and junction dimensions not supplied'},
 {'url':'https://www.gooood.cn/dongchang-elevated-passage-by-atelier-z.htm','claim':'same built-architect account and rooftop platform relationship'},
 {'url':'https://www.archdaily.com/989259/dongchang-elevated-passage-atelier-z-plus','claim':'built architect reference project, source illustrations not embedded'},
 {'url':'https://www.openstreetmap.org/way/964420084','claim':'exact map plan length 47.997728m; ODbL attribution required'},
 {'url':'https://www.openstreetmap.org/way/964420086','claim':'mapped intermediate roof connector bridge, layer=1; neighboring footpaths share exact nodes, but their vertical geometry unspecified'}
 ],
 engineeringReference=json.load(open(E/'dongchang-passage-public.json'))['sources'],
 steppedApproach=dict(wayId='964420084',exactPlanLengthM=float(L),publishedLengthM=48.,relativeDatumStartM=5.37,relativeDatumEndM=9.60,endpointElevationRiseM=rise,adoptedSceneYStart=y0,adoptedSceneYEnd=y1,hypotheticalDiscreteRisers=levels-1,hypotheticalTypicalRiserM=rise/(levels-1),hypotheticalBroadTreadM=L/levels,widthM=w,mesh=stairsstats,overlapPairsOriginalSymmetricalMain=int(prior.sum()),overlapPairsHypotheticalAsymmetricEnvelope=int(hypot.sum()),minCenterlineDistanceM=float(dist.min()),hypothesisOnly='A dedicated cycling centerline with 1.55m external extent (3.1m effective cycle envelope) and remaining combined deck inward avoids overlap in conservative centerline screen. Actual offset orientation/width and junction not sourced; original main unchanged.'),
 roofConnector=dict(wayIds=[x['way']for x in sec],exactMappedPlanLengthM=float(rs[-1]),candidateSurfaceLengthM=float(rrs[-1]),unrenderedMainJunctionGapAlongPathM=float(rs[-1]-rrs[-1]),acceptedLevelHypothesisSceneY=y1,candidateWidthM=2.0,exactStairTopMatchM=float(np.linalg.norm(rq[0]-q[-1])),mainCenterlineEndpointXZ=rq[-1].tolist(),deckMeshEndXZ=rrq[-1].tolist(),mesh=roofstats,description='Exact horizontal OSM leg, nominal flat roof 9.60m relative design datum adopted from north branch endpoint, main shared node at same nominal datum. Source narrative supports roof deck, but middle bridge slope, roof parapet, rooftop height continuity, stair exit handrail openings and structural platform footprint unverified. Existing main guard remains; final 4m-class junction deliberately not constructed.'),
 limitations=['No actual surveyed stair count or as-built elevation profile. The 48m ramp diagnostic is superseded as a geometry hypothesis by architect-described steps.','No unsupported crossing through main guard, no fake ramp accessibility, no source-guaranteed continuous traversal.','The map layer tag 0 on roof footpaths does not establish ground height; exact roof/road transitions still require calibrated building plan/photography.','Both candidates remain disconnected from lower ferry access and the later greenway pending verified grades.','No Blender or browser rendering performed; closed-component geometry only.'])
(OUT/'roof-steps-source-datum-public.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k in ['steppedApproach','roofConnector']},indent=2))
