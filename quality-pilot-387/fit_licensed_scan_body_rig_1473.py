"""Fit body-only joint rig candidates for licensed HSRD static 3D art
assets from known orthographic source-mesh projections (1472). Local
MediaPipe Pose Landmarker model. No real Bund persons, identity
recognition, face landmarks persisted or biometric matching. Reserve
two synthetic view headings for independent reprojection, reject
ambiguous left/right or occluded joints. Not animated or skinned yet.
"""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/bund-pose-mpl');os.environ.setdefault('XDG_CACHE_HOME','/tmp/bund-pose-cache')
from pathlib import Path
import json,numpy as np,cv2,mediapipe as mp,hashlib
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/assets/hsrd-1438/rig-pilot-1472');model=Path('quality-pilot-387/assets/pose-landmarker-1472/pose_landmarker_full.task');D=json.load(open(p/'scan-projections-1472-public.json'));o=p/'body-rig-1473';o.mkdir(exist_ok=True);cv2.setNumThreads(1)
options=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),running_mode=mp.tasks.vision.RunningMode.IMAGE,num_poses=1,min_pose_detection_confidence=.45,min_pose_presence_confidence=.45,min_tracking_confidence=.45,output_segmentation_masks=False)
jointNames={11:'leftShoulder',12:'rightShoulder',13:'leftElbow',14:'rightElbow',15:'leftWrist',16:'rightWrist',23:'leftHip',24:'rightHip',25:'leftKnee',26:'rightKnee',27:'leftAnkle',28:'rightAnkle',29:'leftHeel',30:'rightHeel',31:'leftFootIndex',32:'rightFootIndex'};primary=list(jointNames)[:12]
edges=[(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),(27,29),(29,31),(28,30),(30,32)];observations={};detected=[]
with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
 for q in D['rows']:
  a=np.asarray(Image.open(p/q['file']).convert('RGB'));res=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=a));out={}
  if res.pose_landmarks:
   # Retain only skeleton joints needed to move limbs and torso. Do not
   # persist face/eyes/nose, embeddings or person identification.
   for j,name in jointNames.items():
    L=res.pose_landmarks[0][j];vis=float(L.visibility or 0);pres=float(L.presence or 0);u=float(L.x*q['imageWidth']);v=float(L.y*q['imageHeight']);out[j]={'pixelXY':[u,v],'visibility':vis,'presence':pres}
  observations[q['poseId'],q['viewIndex']]=out;detected.append({'poseId':q['poseId'],'viewIndex':q['viewIndex'],'role':q['role'],'detected':bool(out),'confidentBodyJoints':sum(x['visibility']>.6 and x['presence']>.55 for x in out.values())});print('1473 body pose',q['poseId'],q['viewIndex'],len(out),flush=True)
def weightedMedian(v,w):
 i=np.argsort(v);s=np.cumsum(w[i]);return float(v[i[np.searchsorted(s,.5*s[-1])]])
def get(q,j):
 x=observations[q['poseId'],q['viewIndex']].get(j)
 if not x or x['visibility']<.50 or x['presence']<.5:return None
 u,v=x['pixelXY'];scale=q['pixelsPerM'];return (np.asarray(q['rightWorldXY']),float((u-q['imageWidth']/2)/scale),float((q['bodyGroundImageY']-v)/scale),float(x['visibility']*x['presence']))
def project(P,q):
 return np.array([q['imageWidth']/2+q['pixelsPerM']*(P[:2]@q['rightWorldXY']),q['bodyGroundImageY']-q['pixelsPerM']*P[2]])
rig={};summary=[]
for id in sorted({q['poseId']for q in D['rows']}):
 Q=[q for q in D['rows']if q['poseId']==id];fit=[q for q in Q if q['role']=='fit'];reserve=[q for q in Q if q['role']=='reserve'];joints={};scores=[]
 for j,name in jointNames.items():
  a=[(q,get(q,j))for q in fit];a=[(q,x)for q,x in a if x is not None]
  if len(a)<3:continue
  R=np.array([x[0]for q,x in a]);U=np.array([x[1]for q,x in a]);Z=np.array([x[2]for q,x in a]);W=np.array([x[3]for q,x in a]);best=None
  for k in range(len(a)):
   for m in range(k+1,len(a)):
    M=R[[k,m]]
    if abs(np.linalg.det(M))<.4:continue
    xy=np.linalg.solve(M,U[[k,m]]);zz=weightedMedian(Z,W);err=np.hypot(R@xy-U,zz-Z);mask=err<.095;score=float(W[mask].sum())-.15*float(np.median(err))
    if best is None or score>best[0]:best=(score,mask)
  if not best or best[1].sum()<3:continue
  mask=best[1];rw=np.sqrt(W[mask]);xy=np.linalg.lstsq(R[mask]*rw[:,None],U[mask]*rw,rcond=None)[0];zz=weightedMedian(Z[mask],W[mask]);P=np.r_[xy,zz];fiterr=np.hypot(R@xy-U,zz-Z);rerrs=[]
  for q in reserve:
   x=get(q,j)
   if x is None:continue
   rerrs.append(float(np.hypot(x[0]@xy-x[1],zz-x[2])))
  f=float(np.median(fiterr[mask]));r=float(np.median(rerrs))if rerrs else None;qualified=bool(r is not None and f<.05 and r<.09 and 0<=zz<=Q[0]['meshHeightM']+.10)
  joints[str(j)]={'name':name,'positionM':P.tolist(),'fitViews':int(mask.sum()),'fitResidualMedianM':f,'reservedViews':len(rerrs),'reserveResidualMedianM':r,'qualified':qualified};scores.append({'joint':name,'fitMedianM':f,'reserveMedianM':r,'qualified':qualified})
 lens=[]
 for a,b in edges:
  x=joints.get(str(a));y=joints.get(str(b))
  if x and y:
   l=float(np.linalg.norm(np.asarray(x['positionM'])-np.asarray(y['positionM'])));lens.append({'bodyBone':jointNames[a]+'-'+jointNames[b],'lengthM':l,'qualifiedEndpoints':x['qualified']and y['qualified']})
 qcount=sum(joints.get(str(j),{}).get('qualified',False)for j in primary);summary.append({'poseId':id,'detectedViews':sum(q['detected']for q in detected if q['poseId']==id),'estimatedBodyJoints':len(joints),'qualifiedPrimaryJoints':qcount,'requiredPrimaryJoints':len(primary),'medianFitResidualM':float(np.median([q['fitMedianM']for q in scores]))if scores else None,'medianReservedResidualM':float(np.median([q['reserveMedianM']for q in scores if q['reserveMedianM'] is not None]))if any(q['reserveMedianM']is not None for q in scores)else None,'allPrimaryQualified':qcount==len(primary),'boneLengthChecks':lens});rig[id]=joints
 # Labeled source-geometry projections only, avoid face landmarks.
 proof=Image.new('RGB',(4*384,2*520),'#222');dr=ImageDraw.Draw(proof)
 for q in Q:
  i=q['viewIndex'];im=Image.open(p/q['file']).convert('RGB');g=ImageDraw.Draw(im)
  for a,b in edges:
   ja=joints.get(str(a));jb=joints.get(str(b))
   if ja and jb:g.line([tuple(project(np.asarray(ja['positionM']),q)),tuple(project(np.asarray(jb['positionM']),q))],fill='#33ff99'if ja['qualified']and jb['qualified'] else '#ffbb55',width=3)
  for j,ja in joints.items():
   x,y=project(np.asarray(ja['positionM']),q);g.ellipse((x-3,y-3,x+3,y+3),fill='#33ff99'if ja['qualified']else'#ffbb55')
  im.thumbnail((384,492));xx=(i%4)*384;yy=(i//4)*520;proof.paste(im,(xx,yy));dr.text((xx+3,yy+496),f'view {i} {q["role"]} | body-only projected rig',fill='white')
 proof.save(o/(id+'-rig-proof-private.jpg'),quality=92)
rep={'modelSource':'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task','modelSHA256':hashlib.file_digest(model.open('rb'),'sha256').hexdigest(),'mediapipeVersion':mp.__version__,'modelLicenseReference':'https://github.com/google-ai-edge/mediapipe/issues/6306','fitReserveViewCountsPerPose':[6,2],'bodyJointCountAttempted':len(jointNames),'summary':summary,'limits':'Local body-only joint hypotheses on licensed HSRD scan projections. Orthographic painter projection, detection/triangulation approximate, no actual Bund inhabitants or face/identity tracking. Must inspect joint alignment and bone lengths before any skinning; no animated result.'};(o/'body-rig-1473-public.json').write_text(json.dumps(rep,indent=2));(o/'body-joints-1473-private.json').write_text(json.dumps(rig,indent=2));print(summary,flush=True)
