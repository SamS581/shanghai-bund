"""Align relative COLMAP daytime sparse geometry using six previous
independently landmark-corrected train cameras. Fit orientation from
camera-rotation agreement and metric scale/translation from camera centers.
Leave each old anchor out in turn; reject unsupported local coordinate
claims. No appearance reserve photos or colors used. A detached southern
model needs separate physical controls and is not silently aligned."""
from pathlib import Path
import json,numpy as np,pycolmap as C
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349');Q=json.load(open('quality-pilot-387/day-train-pose-1140/source-poses-1140-private.json'));S={r['name']:r for r in json.load(open(p/'input-1349-private.json'))}
def rotmean(A):
 U,_,V=np.linalg.svd(np.mean(A,axis=0));H=np.eye(3);H[2,2]=np.linalg.det(U@V);return U@H@V
def angle(A):return np.degrees(np.arccos(np.clip((np.trace(A)-1)/2,-1,1)))
def fit(entries):
 A=rotmean(np.array([z['R0'].T@z['R'] for z in entries]));X=np.array([z['C'] for z in entries])@A.T;Y=np.array([z['C0'] for z in entries]);xc=X-X.mean(0);yc=Y-Y.mean(0)
 scale=np.sum(xc*yc)/np.maximum(np.sum(xc**2),1e-12);T=Y.mean(0)-scale*X.mean(0);return A,scale,T
def estimate(e,A,s,T):return A@e['C']*s+T,e['R']@A.T
G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open('quality-pilot-387/physical-walk-envelope-500.json'))['samples'])
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3.-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
# Reserved 3rd lamp from earlier physical control fitting, evaluate new SfM
# pose against same independent coordinate; no fitting to this pixel here.
obs=[[307,181.8],[258.5,182.0],[233.3,180.],[182.5,182.],[200.,184.],[251.2,192.8]]
L={q['name']:q for q in json.load(open('quality-pilot-387/rail-lamp-anchors-497.json'))};lo,hi=np.asarray(L['lamp pole.008']['lo']),np.asarray(L['lamp pole.008']['hi']);lamp=np.array([(lo[0]+hi[0])/2,hi[2]+.35,-(lo[1]+hi[1])/2])
def lamp_err(C0,R0,k,i):
 a=R0@(lamp-C0)
 if a[2]<=0:return None
 fx,fy,cx,cy=np.asarray(k)*[512,384,512,384];uv=np.array([fx*a[0]/a[2]+cx,fy*a[1]/a[2]+cy]);return float(np.linalg.norm(uv-np.array(obs[i])))
reps=[]
for folder in sorted((p/'models').iterdir()):
 if not folder.is_dir():continue
 R=C.Reconstruction(folder);entries=[];allimg=[]
 for im in R.images.values():
  if not im.has_pose:continue
  r=S[im.name];C1=im.projection_center();R1=im.cam_from_world().rotation.matrix();e={'name':im.name,'id':r['id'],'C':C1,'R':R1,'oldIndex':r['oldIndex'],'intrinsics':list(R.cameras[im.camera_id].params)}
  allimg.append(e)
  if r['oldIndex'] is None:continue
  q=Q[str(r['oldIndex'])];e['C0']=np.asarray(q['C']);e['R0']=np.asarray(q['R']);e['Knormalized']=q['Knormalized'];entries.append(e)
 if len(entries)<3:
  reps.append({'model':folder.name,'registeredImages':len(allimg),'oldAnchors':len(entries),'qualifiedMetricAlignment':False,'reason':'Insufficient prior metric anchors'});continue
 spread=max(np.linalg.norm(a['C0']-b['C0']) for a in entries for b in entries)
 if spread<4.:
  reps.append({'model':folder.name,'registeredImages':len(allimg),'oldAnchors':len(entries),'qualifiedMetricAlignment':False,'reason':'Old anchors lack metric baseline'});continue
 A,s,T=fit(entries);cv=[]
 for e in entries:
  A0,s0,T0=fit([z for z in entries if z is not e]);c,r=estimate(e,A0,s0,T0);i=e['oldIndex'];cv.append({'oldIndex':i,'centerResidualM':float(np.linalg.norm(c-e['C0'])),'orientationResidualDeg':float(angle(r@e['R0'].T)),'reservedLampErrorPx512':lamp_err(c,r,e['Knormalized'],i),'oldReservedLampErrorPx512':lamp_err(e['C0'],e['R0'],e['Knormalized'],i)})
 M=np.median([z['centerResidualM'] for z in cv]);theta=np.median([z['orientationResidualDeg'] for z in cv]);lamps=[z['reservedLampErrorPx512'] for z in cv if z['reservedLampErrorPx512'] is not None];qual=bool(s>0 and M<1.2 and theta<3. and len(lamps)>=3 and np.median(lamps)<12.)
 poses={};P=[];colors=[];errors=[];tracks=[]
 for e in allimg:
  c,r=estimate(e,A,s,T);f,px,py,k1,k2=e['intrinsics'];poses[e['name']]={'id':e['id'],'C':c.tolist(),'R':r.tolist(),'Knormalized':[f/2016,f/1512,px/2016,py/1512],'radial':[k1,k2],'oldIndex':e['oldIndex'],'candidateOnly':True}
 for point in R.points3D.values():
  if point.track.length()<3 or point.error>2.:continue
  P.append(A@point.xyz*s+T);colors.append(point.color);errors.append(point.error);tracks.append(point.track.length())
 P=np.asarray(P).reshape(-1,3);colors=np.asarray(colors).reshape(-1,3);rel=P[:,1]-gy(P[:,0],P[:,2]);left=np.interp(P[:,2],E[:,0],E[:,1])+np.interp(P[:,2],E[:,0],E[:,2]);rgb=colors.astype('f4')/255;leaf=(rgb[:,1]>rgb[:,0]*.97)&(rgb[:,1]>rgb[:,2]*1.13)&(rgb[:,1]-rgb[:,2]>.018)&(rgb.mean(1)<.49)&(rel>1)&(rel<24)&((left-P[:,0])>.75)&((left-P[:,0])<42)&(P[:,2]>30)&(P[:,2]<155)
 np.savez_compressed(p/f'aligned-sparse-{folder.name}-1350-private.npz',positions=P,colors=colors,reprojection=np.asarray(errors),trackLength=np.asarray(tracks),greenCanopyCandidate=leaf)
 (p/f'aligned-poses-{folder.name}-1350-private.json').write_text(json.dumps({'qualifiedMetricAlignment':qual,'poses':poses},indent=2))
 reps.append({'model':folder.name,'registeredImages':len(allimg),'oldAnchors':len(entries),'priorMetricAnchorSpanM':float(spread),'fitScale':float(s),'leaveOneOut':cv,'medianLeaveOneOutCenterM':float(M),'medianLeaveOneOutOrientationDeg':float(theta),'medianReservedLampErrorPx512':float(np.median(lamps)) if lamps else None,'qualifiedMetricAlignment':qual,'track3PointsAtMax2px':len(P),'greenCanopyCandidates':int(leaf.sum()),'limits':'Sparse matched point colors and local-coordinate candidates only. Old metric anchors themselves approximate geometric fits. Unqualified models must not enter scene.'})
for r in reps:print(r,flush=True)
(p/'alignment-1350-public.json').write_text(json.dumps({'models':reps,'limits':'Train-only metric alignment and leave-one-old-camera-out evaluation. Not exact surveyed geometry or appearance reserve evaluation. Separate southern orientation must use independent landmark controls.'},indent=2))
