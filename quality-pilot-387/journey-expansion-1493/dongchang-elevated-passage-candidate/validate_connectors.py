"""Route connectivity and a discrete source-datum northern ramp diagnostic.
Only the exact 48m north walking approach is written to a new mesh: likely
correspondence with design paper's 48m walking approach, not surveyed
as-built match. All unresolved connecting path grades remain absent.
"""
from pathlib import Path
import json, numpy as np
ROOT=Path(__file__).resolve().parent
# reuse only definitions; does not generate or overwrite any original mesh.
src=(ROOT/'build.py').read_text().split('# Actual mapped OSM chain')[0]
exec(compile(src,'mesh_and_map_definitions','exec'))
OUT=ROOT/'connector-diagnostic';OUT.mkdir(exist_ok=True)
E=ROOT/'engineering-profile-variant'
a=np.load(E/'centerline-private-reference.npz')
jr=json.load(open(E/'dongchang-passage-public.json'))
rr=json.load(open(ROOT/'route-alternative-public.json'))['results'][0]
raw,sections=chain(['1168223631','964420075','964420076','1167918418'])
rawS=cumulative(raw)
def anchor(node):
 q=N[node];idx=np.argmin(np.linalg.norm(raw-q,axis=1));assert np.linalg.norm(raw[idx]-q)<1e-6
 return dict(node=node,rawStationM=float(rawS[idx]),XZ=q.tolist(),candidateInterpolatedY=float(np.interp(rawS[idx],a['station'],a['Y'])))
A=anchor('8496653320');B=anchor('4867879903')
assert abs(A['rawStationM']-B['rawStationM']-101.77963664240553)<1e-6
# Group actual graph edges and record all relevant key path changes.
import itertools
legs=[]
for wid,g in itertools.groupby(rr['edges'],key=lambda x:x['wayId']):
 g=list(g);legs.append(dict(wayId=wid,fromNode=g[0]['fromNode'],toNode=g[-1]['toNode'],lengthM=float(sum(x['lengthM']for x in g)),fromXZ=N[g[0]['fromNode']].tolist(),toXZ=N[g[-1]['toNode']].tolist(),layer=g[0]['layer'],highway=g[0]['highway'],bridge=g[0]['bridge'],tunnel=g[0]['tunnel'],mapExplicitFootEvidence=g[0]['mapExplicitFootEvidence'],architectPublicUseEvidence=g[0]['architectPublicUseEvidence']))
# Architectural paper's north walking branch 48m matches exact OSM bridge way length.
# Datum offsets use north cycling start 4.54m -> adopted nominal scene y -3.43.
# Only endpoint constraints supported, slope interpolation explicitly estimated.
rp,nn,t=way('964420084');rs,q=sample(rp,.6);q=smooth(q,1);pn,_=perp(q)
height=BASE+np.interp(rs,[0,rs[-1]],[5.37-4.54,9.60-4.54])
width=np.full(len(q),2.7) # published narrowest total width 2.7 on walking-only bridge
m=Mesh();m.strip(q,height,pn,-width/2,width/2,.48,1,'diagnostic north walking ramp with two engineering relative endpoint elevations')
m.rails(q,height,pn,width,'diagnostic north ramp')
mstats=m.save(OUT/'north-48m-ramp-endpoint-diagnostic.npz')
# Quantify opposing deck extents to explain why grade constraint alone not enough.
pm=a['xz'];hm=a['Y'];wm=a['width'];sm=a['station'];nm,_=perp(pm)
dist=np.linalg.norm(q[:,None]-pm[None,:],axis=-1)
dy=np.abs(height[:,None]-hm[None,:])
# Centerline-distance conservative overlap screen; exact triangle intersection not implied.
overlap=dist<(width[:,None]+wm[None,:])/2
conf=overlap&(dy<2.5)
ij=np.argwhere(conf)
# Proposed minimum map-supported offset asymmetry: dedicated cycling lane centered
# on map; running lane would be on inner normal side per actual branch geometry.
# Not built because side allocation not surveyed.
signed=np.sum((q[:,None,:]-pm[None,:,:])*nm[None,:,:],axis=-1)
closest=np.argmin(dist,axis=1);side=signed[np.arange(len(q)),closest]
# Show how few conflicting points remain if one hypothetically used a 3m cycling
# lane alone, not claiming this is actual deck envelope.
conf3=dist<((width[:,None]+3.0)/2);conf3 &=dy<2.5
# Mapped roof-level connector enters main deck's lateral guard, currently unbroken.
p82,n82,t82=way('964420082');s82,p82q=sample(p82,.1)
# route from branch roof to main; find cross between outside, inside candidate deck.
dd=[]
for x in p82q:
 d,i,f,station=closest_path(x,pm,sm);dd.append([d,station,float(np.interp(station,sm,wm)/2)])
dd=np.array(dd);cross=np.flatnonzero(dd[:,0]<dd[:,2]+.05)
ix=int(cross[0]);q0=p82q[ix];j0=int(np.argmin(abs(sm-dd[ix,1])));entrySide=1 if np.dot(q0-pm[j0],nm[j0])>0 else -1
guide={'pointXZ':q0.tolist(),'candidateMainEdgeStationM':float(dd[ix,1]),'candidateSideNormalSign':entrySide,'distanceAlong964420082M':float(s82[ix]),'unbrokenMainGuardAtThisConnection':True,'meshPromotion':'Need actual grade-matched platform, confirmed physical guard break and connection; leave no claimed passage.'}
rep={'status':'route diagnostic plus unselected 48m ramp geometry; no continuous physical route promoted',
 'strictRoute':{k:v for k,v in rr.items() if k not in ['edges','polylineXZ']},
 'exactBridgeTraversal':{'way':'1167918418','direction':'northbound from stair junction to roof branch junction','from':A,'to':B,'lengthM':A['rawStationM']-B['rawStationM']},
 'routeLegs':legs,
 'firstMainConnection':{'stairOSM':'1168223632','stairsMappedPlanM':jr['stairs']['actualPlanLengthM'],'topMappedNode':A,'tomodelEdgeStationM':jr['stairs']['inferredDeckEdgeStationM'],'lowerMappedNode':jr['stairs']['endNode'],'lowerThresholdLevelVerified':False,'candidateRiseOnlyM':jr['stairs']['assumedRiseM']},
 'northMainConnection':{'joinWay':'964420082','mappedEndpoint':B,'publishedNorthRoofDatumM':9.60,'candidateRoofY':BASE+(9.60-4.54),'candidateMatchAtMainM':abs(B['candidateInterpolatedY']-(BASE+9.60-4.54)), 'priorRoofPathWayIds':['964420082','964420086','964420085'],'unmodeledLengthM':sum(x['lengthM'] for x in legs if x['wayId'] in ['964420082','964420086','964420085']), 'guardIssue':guide},
 'northApproachRampDiagnostic':{'osmWay':'964420084','lengthM':float(rs[-1]),'publishedNorthWalkingApproachM':48,'differenceM':float(rs[-1]-48),'startNode':nn[0],'endNode':nn[-1],'sourceRelativeHeightIncreaseM':9.60-5.37,'interpolationSlopeAssumed':float((9.60-5.37)/rs[-1]),'adoptedNorthCycleDatumTransform':BASE-4.54,'candidateStartY':float(height[0]),'candidateEndY':float(height[-1]),'publishedTotalNarrowWidthM':2.7,'mesh':mstats,'preliminaryEngineeringCorrespondenceNotSurvey':True,'candidateMainNearOverlapPairsBelow2_5mDelta':int(conf.sum()),'candidateMinCenterlineDistanceM':float(dist.min()),'allClosestRampPointsSideNegativeNormal':bool(np.all(side<0)),'hypothetical3mCycleOnlyMainEnvelopeOverlapPairsBelow2_5m':int(conf3.sum()),'limitations':'Published start/end datums and near-exact 48m length strongly support correspondence; actual station height profile and bridge shape unknown. Existing main candidate is wide symmetric and overlaps this physically separate ramp; no integration authorized or selected. Do not render ramp with present main. Actual walking branch and cycling/run lane offset needs plan/elevation registration.'},
 'unknowns':['Actual lower ferry exit threshold/pontoon and underground passage geometry and elevation','Height/width and opening of roof plateau connectors 964420082/086/085','Proof of public lane access and physical widths for 1167918418 despite architect-documented public bridge','Ground profile and lower connection of north walking approach, incl way964420092','Height and accessible route of later footways, marked sidewalk segments, steps and ring ingress'],
 'limits':'No new measured grade, no actual ray/visual proof of surrounding scene, no invented height for unresolved roof path ways; local ramp diagnostic is source-endpoint-constrained but unselected.'}
(OUT/'connector-validation-public.json').write_text(json.dumps(rep,indent=2))
np.savez_compressed(OUT/'north-48m-ramp-centerline.npz',station=rs,xz=q,Y=height,width=width)
print({k:v for k,v in rep.items() if k not in ['routeLegs','unknowns']})
