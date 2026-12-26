"""Orthographic geometry projections of licensed HSRD static 3D scans,
at known synthetic camera matrices. Body-rig estimation inputs only,
not source camera photographs/identification, not photoreal render.
No actual Bund persons. Store exact projection so later 2D joint
observations can be triangulated into the existing scan geometry.
"""
import json,numpy as np,cv2,math
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/assets/hsrd-1438');o=p/'rig-pilot-1472';o.mkdir(exist_ok=True);D=json.load(open(p/'acquisition-1441-public.json'));cv2.setNumThreads(1);W,H=512,672;rows=[]
selected=['HSR0027-Body-004','HSR0112-Body-062','HSR0040-Body-004']
for id in selected:
 q=next(q for q in D['assets']if q['poseId']==id and q['lod']=='lod2');d=p/'mesh-1441'/q['path'];V=[];UV=[];F=[];J=[]
 for line in (d/'mesh.obj').open():
  if line.startswith('v '):V.append([float(a)for a in line.split()[1:4]])
  elif line.startswith('vt '):UV.append([float(a)for a in line.split()[1:3]])
  elif line.startswith('f '):
   t=[a.split('/')for a in line.split()[1:]];a=[int(x[0])-1 for x in t];b=[int(x[1])-1 for x in t]
   for i in range(1,len(a)-1):F.append((a[0],a[i],a[i+1]));J.append((b[0],b[i],b[i+1]))
 V=np.asarray(V,'f4');UV=np.asarray(UV,'f4');F=np.asarray(F,'i4');J=np.asarray(J,'i4');mn=V.min(0);mx=V.max(0);C=(mx+mn)/2;C[2]=mn[2];V-=C;height=float(np.ptp(V[:,2]));I=np.asarray(Image.open(d/'diffuse.jpg').convert('RGB'));h,w=I.shape[:2];cent=UV[J].mean(1);color=I[np.clip(((1-cent[:,1])*(h-1)).astype('i4'),0,h-1),np.clip((cent[:,0]*(w-1)).astype('i4'),0,w-1)].astype('f4')
 P=V[F];N=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]);N/=np.maximum(np.linalg.norm(N,axis=1)[:,None],1e-8);scale=(H-76)/height;centerY=H-36.
 for a in range(8):
  th=a*math.pi/4;direction=np.array([math.cos(th),math.sin(th),0.],'f4');right=np.array([-math.sin(th),math.cos(th),0.],'f4');px=W/2+scale*(V@right);py=centerY-scale*V[:,2];depth=(P.mean(1)@direction);coords=np.rint(np.stack([px,py],axis=1)).astype('i4');bg=np.full((H,W,3),(218,217,214),'u1');light=np.array([direction[0]*.65,direction[1]*.65,.76]);shade=.64+.36*np.clip(abs(N@light),0,1);col=np.uint8(np.clip(color*shade[:,None],0,255))
  for i in np.argsort(depth):
   if np.any(coords[F[i]]<-20) or (coords[F[i]][:,0]>W+20).all()or(coords[F[i]][:,1]>H+20).all():continue
   cv2.fillConvexPoly(bg,coords[F[i]],tuple(int(x)for x in col[i]),lineType=cv2.LINE_8)
  f=f'{id}-view-{a:02d}.jpg';Image.fromarray(bg).save(o/f,quality=94)
  rows.append({'poseId':id,'viewIndex':a,'file':f,'azimuthDeg':a*45,'rightWorldXY':right[:2].tolist(),'cameraDirectionWorldXY':direction[:2].tolist(),'pixelsPerM':scale,'bodyGroundImageY':centerY,'imageWidth':W,'imageHeight':H,'role':'reserve'if a in (2,6)else'fit','meshHeightM':height})
 print('1472 projected licensed scan',id,len(V),len(F),flush=True)
rep={'rows':rows,'source':D['sourcePage'],'license':D['license'],'credit':D['credit'],'limits':'Orthographic textured triangle projection of licensed scanned 3D geometry with approximate painter depth order/face shading. No actual Bund person images, no identity classification or face match. Exact image projection for body-only joint triangulation; not a physical render or animation.'};(o/'scan-projections-1472-public.json').write_text(json.dumps(rep,indent=2));print('projection views',len(rows),flush=True)
