"""Training-only dense photometric plane sweep for known bounded tower fronts.
Optimize a fixed vertical plane in anchor camera depth and horizontal normal
rotation against calibrated independent training views. Two training cameras
reserved for internal model choice; true whole-photo holdouts unaccessed.
"""
import json,zipfile,io,numpy as np,cv2
from pathlib import Path
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-sixth-tower-face-prep-private.json'));Q={q['name']:q for q in json.load(open(R/'original-corridor-sixth-tower-face-marks-private.json'))};C=json.load(open(R/'original-corridor-sixth-forward-train-cameras-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);anchor=next(q for q in C if q['row']==156);O=B@np.asarray(anchor['cameraLocalM']);A=np.asarray(anchor['cameraFrame']);f=float(anchor['focalPx']);pr=np.asarray(anchor['principal']);Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];cv2.setNumThreads(1)
views=[]
for q in C:
 row=q['row'];po=poses[row];assert q['part']==po['role']=='train';im=cv2.imread(str(R/f'original-corridor-sixth-forward-{row}-train-source-private.jpg'))[...,::-1].astype(np.float32)/255.;lab=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{po["id"]}-labels.png'))));h,w=im.shape[:2];gx,gy=np.meshgrid(np.arange(w,dtype=np.float32)+.5,np.arange(h,dtype=np.float32)+.5);dr=np.stack([(gx-q['principal'][0])/q['focalPx'],(gy-q['principal'][1])/q['focalPx'],np.ones_like(gx)],-1)@np.asarray(q['cameraFrame']);dr/=np.linalg.norm(dr,axis=-1,keepdims=True);r=dr@np.asarray(po['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));lh,lw=lab.shape;sem=lab[np.clip((.5-el/np.pi)*lh,0,lh-1).astype(int),(((theta/(2*np.pi)+.5)%1)*lw).astype(int)];mask=np.isin(sem,(2,3));views.append((row,B@np.asarray(q['cameraLocalM']),np.asarray(q['cameraFrame']),np.asarray(q['principal']),q['focalPx'],im,mask.astype(np.uint8)))
anchorIm=next(v[5]for v in views if v[0]==156);reserved={150,168};results=[]
for d in D:
 name=d['name'];poly=np.asarray(Q[name]['polygon'],float);lo=poly.min(0);hi=poly.max(0);gx,gy=np.meshgrid(np.arange(lo[0]+1,hi[0],2.),np.arange(lo[1]+1,hi[1],2.));pp=np.stack([gx,gy],-1).reshape(-1,2);good=np.array([cv2.pointPolygonTest(poly.astype(np.float32),tuple(x),False)>=0 for x in pp]);pp=pp[good];rays=np.c_[(pp-pr)/f,np.ones(len(pp))]@A@B.T;pix=pp.astype(int);source=anchorIm[pix[:,1],pix[:,0]];verts=np.asarray(d['vertices']);co=verts.mean(0);_,_,vh=np.linalg.svd(verts[:,:2]-verts[:,:2].mean(0));normal=vh[-1];axis=(O[:2]-co[:2]);axis/=np.linalg.norm(axis);normal*=np.sign(normal@axis)
 center=poly.mean(0);ray=np.r_[(center-pr)/f,1.]@A@B.T;initial=((co[:2]-O[:2])@normal)/(ray[:2]@normal)
 # Keep anchor outline/known normals, sweep a broad physical depth interval.
 # Training photometric score penalizes unmatched semantic pixels rather
 # than picking a visually agreeable but aliased single photograph.
 def measure(depth,theta):
  t=np.deg2rad(theta);n=np.array([normal[0]*np.cos(t)-normal[1]*np.sin(t),normal[0]*np.sin(t)+normal[1]*np.cos(t)]);centerW=O+ray*depth;den=rays[:,:2]@n
  if np.any(abs(den)<.05):return None
  V=O+rays*((centerW[:2]-O[:2])@n/den)[:,None];scores=[];holds=[];coverage=[]
  for row,cam,M,pix0,f0,im,mask in views:
   if row==156:continue
   v=(V-cam)@B@M.T;px=pix0+f0*v[:,:2]/v[:,2:];mx=px[:,0].reshape(1,-1).astype(np.float32)-.5;my=px[:,1].reshape(1,-1).astype(np.float32)-.5;col=cv2.remap(im,mx,my,cv2.INTER_LINEAR).reshape(-1,3);q=cv2.remap(mask,mx,my,cv2.INTER_NEAREST).ravel()>0;q&=v[:,2]>75
   frac=float(q.mean());coverage.append(frac)
   if frac<.3:score=.45
   else:
    # Small exposure offset only; preserve window-pattern disagreement.
    delta=np.clip(np.median(col[q]-source[q],axis=0),-.055,.055);err=np.mean(abs(col[q]-source[q]-delta),axis=1);score=float(np.mean(np.minimum(err,.35))+.18*(1-frac))
   (holds if row in reserved else scores).append(score)
  return dict(depth=float(depth),normalRotation=float(theta),fitError=float(np.mean(scores)),internalReserveError=float(np.mean(holds)),medianSemanticCoverage=float(np.median(coverage)),normal=n.tolist(),centerWorld=centerW.tolist())
 candidates=[]
 for z in np.arange(max(140.,initial*.62),initial*1.38+1,15.):
  for theta in (-36,-24,-12,0,12,24,36):
   a=measure(z,theta)
   if a:candidates.append(a)
 baseline=measure(initial,0.);candidates.sort(key=lambda q:q['fitError']);best=candidates[0]
 for z in np.arange(best['depth']-15,best['depth']+16,3.):
  for theta in np.arange(best['normalRotation']-10,best['normalRotation']+11,4.):
   a=measure(z,theta)
   if a:candidates.append(a)
 candidates.sort(key=lambda q:q['fitError']);best=candidates[0];selected=bool(best['fitError']<baseline['fitError']*.97 and best['internalReserveError']<baseline['internalReserveError']*.98 and best['medianSemanticCoverage']>.9);r=dict(name=name,anchorSamples=len(pp),baseline=baseline,best=best,selected=selected,fitCandidates=len(candidates),internalReserveRows=sorted(reserved),limits='Dense cross-view training photometric score on bounded tower planes and two internal training-camera reserves. True whole-photo holdouts never read. No final geometry selection until independent actual renders.');results.append(r);print(name,'base',baseline['depth'],baseline['fitError'],baseline['internalReserveError'],'best',best['depth'],best['normalRotation'],best['fitError'],best['internalReserveError'],'select',selected,flush=True)
(R/'original-corridor-sixth-tower-plane-sweep-private.json').write_text(json.dumps(results,indent=2))
