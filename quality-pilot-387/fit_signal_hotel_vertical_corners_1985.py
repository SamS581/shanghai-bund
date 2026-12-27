"""Triangulate actual hotel shaft vertical structural edges as lines,
not repetitive window centers. A true vertical edge has common world XZ
regardless of point height. Manual source-only silhouettes/stone corners,
independent whole-photo reserve marks separate."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');cams=json.load(open(O/'hotel-architecture-training-cameras-private.json'))
# Reviewed quarter-screen grid marks are stored privately, then converted
# to original native calibrated camera coordinates by exact crop/scale.
M=json.load(open(O/'hotel-architecture-manual-corner-marks-private.json'))
def native(x,rec):return np.array(rec['origin'])+np.array(x)/np.array(rec['scale'])
def bearing(uv,q):
 K=np.array(q['K']);A=np.array(q['frame']);d=np.array([(uv[0]-K[0,2])/K[0,0],(uv[1]-K[1,2])/K[1,1],1.])@A;d=d[[0,2]];return d/np.linalg.norm(d)
old=np.array([np.load(O/'hotel-wall-9-10-visibility-private.npz')['vertices'][0,[0,2]],np.load(O/'hotel-wall-9-10-visibility-private.npz')['vertices'][1,[0,2]],np.load(O/'hotel-wall-10-11-visibility-private.npz')['vertices'][1,[0,2]],np.load(O/'hotel-wall-11-0-visibility-private.npz')['vertices'][1,[0,2]]])
fit=[];report=[]
for k in range(4):
 rays=[]
 for i,s in M.items():
  q=cams[i];c=np.array(q['centerMap'])[[0,2]];a=s['edges'][k]
  if a is None:continue
  for pt in a:
   uv=native(pt,s);d=bearing(uv,q);n=np.array([-d[1],d[0]]);rays.append((c,d,n,int(i),uv.tolist()))
 A=np.array([r[2]for r in rays]);B=np.array([r[2]@r[0]for r in rays]);pred=np.linalg.lstsq(A,B,rcond=None)[0]
 robust=least_squares(lambda x:A@x-B,pred,loss='soft_l1',f_scale=.45).x;err=A@robust-B;prior=A@old[k]-B
 # Leave-one-camera-out robust fit, independent of repeated marks in same view.
 held=[]
 for i in sorted(set(r[3]for r in rays)):
  take=np.array([r[3]!=i for r in rays]);e=least_squares(lambda x:A[take]@x-B[take],robust,loss='soft_l1',f_scale=.45).x
  held.append({'sourceRow':i,'priorMedianBearingResidualM':float(np.median(abs(prior[~take]))),'candidateMedianBearingResidualM':float(np.median(abs(A[~take]@e-B[~take])))})
 fit.append(robust.tolist());report.append({'edge':k,'sourceViews':len(set(r[3]for r in rays)),'marks':len(rays),'oldMedianBearingResidualM':float(np.median(abs(prior))),'candidateMedianBearingResidualM':float(np.median(abs(err))),'horizontalDisplacementM':float(np.linalg.norm(robust-old[k])),'leaveOneCameraOut':held})
 print(k,'old',old[k],'fit',robust,'prior/new',np.median(abs(prior)),np.median(abs(err)),'LOO',np.median([x['candidateMedianBearingResidualM']for x in held]))
# Independent reserve whole photos: overlay inferred vertical line in
# corrected camera without using those pictures to locate the line.
res=json.load(open(O/'hotel-wall-reserve-camera-private.json'))
for i,q in {**cams,**res}.items():
 if i in res:q=res[i]
 img=Image.open(O/q['sourceFile']).convert('RGB');d=ImageDraw.Draw(img);A=np.array(q['frame']);K=np.array(q['K']);C=np.array(q['centerMap'])
 for k,(o,f)in enumerate(zip(old,np.array(fit))):
  for p,col in [(o,'yellow'),(f,'cyan')]:
   V=np.array([[p[0],h,p[1]]for h in [34,66]]);v=(V-C)@A.T
   if np.min(v[:,2])<=0:continue
   uv=v[:,:2]/v[:,2,None]*K[0,0]+K[:2,2];d.line([tuple(uv[0]),tuple(uv[1])],fill=col,width=3);d.text(tuple(uv[1]),str(k),fill=col)
 img.thumbnail((900,600));img.save(O/f'hotel-architecture-corner-fit-overlay{i}-private.jpg')
(O/'hotel-architecture-corner-fit-private.json').write_text(json.dumps({'priorCornersXZ':old.tolist(),'fittedCornersXZ':fit},indent=2));(O/'hotel-architecture-corner-fit-public.json').write_text(json.dumps({'limits':'Manual actual vertical stone corner edges across training views only; leave-one-camera-out bearing check; actual complete reserve overlays must be inspected before geometry change.','edges':report},indent=2))
