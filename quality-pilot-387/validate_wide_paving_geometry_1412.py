"""Independent spatial validation of central measured stone grid on
wider promenade source pixels (outside current 6.4m navigation). Same
native training cameras, distinct spatial regions; not independent
appearance holdouts. Extend material only onto corroborated physical
ground, no navigability change or exact per-vertex survey claim."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/route-native-joints-1399');d=p/'wide-1411';o=d/'extent-1412';o.mkdir(exist_ok=True);Q=json.load(open(d/'segments-1399-wide-private.json'));M=json.load(open(d/'segments-1399-wide-public.json'))['rows'];F=json.load(open(p/'fit-1401/route-joints-1401-public.json'));A=np.load('quality-pilot-387/wide-edge-crowd-1180/wide-occupancy-1180-private.npz');G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];cv2.setNumThreads(1)
def cluster(q,n):
 pairs=[]
 for z in q:
  P=np.array(z['endpointsXZ']);dv=P[1]-P[0];dv/=np.linalg.norm(dv)
  if abs(dv@n)>.16:continue
  pairs.append((float(P.mean(0)@n),z['lengthM']))
 cl=[]
 for x,w in sorted(pairs):
  if cl and x-cl[-1][0][-1]<.075:cl[-1][0].append(x);cl[-1][1].append(w)
  else:cl.append(([x],[w]))
 return np.asarray([np.average(a,weights=b) for a,b in cl if sum(b)>.60])
rows=[];summary=[];step=.15
for t in F['tiles']:
 tile=t['tile'];theta=t['orientationRadians'];axes=[np.array([np.cos(theta),np.sin(theta)]),np.array([-np.sin(theta),np.cos(theta)])];cam=[q for q in M if q['tile']==tile and q['orthogonalFamilySegments']>=8]
 for q in cam:
  dev=float(np.degrees(abs(np.angle(np.exp(4j*(np.deg2rad(q['orientationDegModulo90'])-theta)))/4)));camrow={'tile':tile,'camera':q['camera'],'stationM':q['stationM'],'orientationDifferenceDeg':dev,'axes':[]}
  for a,n in zip(t['axes'],axes):
   if not a.get('qualifiedPitch'):continue
   x=cluster([z for z in Q if z['camera']==q['camera']],n)
   if len(x)<3:continue
   pitch=a['pitchM'];P=np.linspace(0,1,501,endpoint=False);rr=abs((x[:,None]/pitch-P[None,:]+.5)%1-.5)*pitch;best=float(np.min(np.median(rr,axis=0)));fixed=float(np.median(abs((x/pitch-a['phase']+.5)%1-.5)*pitch));camrow['axes'].append({'axis':a['axis'],'lineCenters':len(x),'centralPitchM':pitch,'wideSamePitchBestPhaseResidualM':best,'wideCentralFixedPhaseResidualM':fixed,'qualifiedPitchGeometry':best<.10})
  rows.append(camrow)
 rs=[r for r in rows if r['tile']==tile and r['orientationDifferenceDeg']<3.5 and r['axes']];qualified=bool(len(rs)>=2 and all(any(a['qualifiedPitchGeometry'] for a in r['axes']) for r in rs));d2=next(x for x in G['tiles'] if x['tile']==tile)
 # Existing independent measured static ground coverage already verified
 # in 1180. Wider material extension is a visual surface, not new walking
 # clearance; limit actual physical region and feather to retained prior.
 z0,z1=d2['boundsXZ'][1::2];j=(A['Z']>=z0)&(A['Z']<z1);outsideSupport=A['supported'][j];wideM2=float(outsideSupport.sum()*.6*.7);wideRender=False
 if qualified and wideM2>10:
  xx=A['X'][j];zz=A['Z'][j];ok=(A['groundViews'][j]>=3)&(A['semanticViews'][j]>=4)&A['inside'][j];safeL=A['safeL'][j];safeU=A['safeU'][j];# source-supported outer width per longitudinal lattice row
  left=safeL.copy();right=safeU.copy()
  for i in range(len(zz)):
   if ok[i].any():
    left[i]=min(safeL[i],float(xx[i,ok[i]].min())-.15);right[i]=max(safeU[i],float(xx[i,ok[i]].max())+.15)
  left=np.maximum(left,A['L'][j]+.15);right=np.minimum(right,A['U'][j]-.15)
  # No extrapolation onto rail or beyond physical observed stone. Short
  # interior holes between central floor and support endpoints are physical
  # material analogues, not observed individual stones.
  x0=float(np.floor((left.min()-.6)/step)*step);x1=float(np.ceil((right.max()+.6)/step)*step);W=int(round((x1-x0)/step));H=int(round((z1-z0)/step));X,Z=np.meshgrid(x0+(np.arange(W)+.5)*step,z0+(np.arange(H)+.5)*step);L=np.interp(Z,zz,left,left=safeL[0],right=safeL[-1]);U=np.interp(Z,zz,right,left=safeU[0],right=safeU[-1]);gate=np.clip(np.minimum(X-L,U-X)/.75,0,1);gate*=np.clip(np.minimum(Z-z0,z1-Z)/.60,0,1);im=np.uint8(gate*255+.5);Image.fromarray(im).save(o/(tile+'-extent-private.png'));wideRender=True;extent={'boundsXZ':[x0,z0,x0+W*step,z0+H*step],'gridM':step,'medianExtendedWidthM':float(np.median(right-left)),'candidateGateM2':float((gate>.5).sum()*step**2),'file':tile+'-extent-private.png'}
 else:extent=None
 summary.append({'tile':tile,'spatialReserveCameras':len(rs),'qualifiedWiderGeometry':qualified,'existingMeasuredWideSupportM2':wideM2,'wideMaterialGatePrepared':wideRender,'extent':extent})
rep={'tiles':summary,'cameraRows':rows,'qualifiedWiderTiles':sum(q['qualifiedWiderGeometry'] for q in summary),'preparedWideMaterialTiles':sum(q['wideMaterialGatePrepared'] for q in summary),'existingMeasuredSupportOutsideNavigationM2':sum(q['existingMeasuredWideSupportM2'] for q in summary if q['wideMaterialGatePrepared']),'limits':'Spatial source reserve outside center walk, central pitch geometry compared on outside source lines, same native camera sets. Existing stereo-confirmed wider ground support 1180, bounded visual material interpolation within mapped actual pavement. No nav or actual renderer claim.'};(o/'wide-paving-1412-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k not in ('tiles','cameraRows')},flush=True)
