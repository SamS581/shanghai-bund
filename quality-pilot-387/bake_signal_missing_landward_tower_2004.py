"""Bake six-view training-only source appearance onto a physical faceted
upper tower. The measured landmarks constrain the roof and shoulder outline;
central front depth and rear/body closure are geometrically inferred. No
unobserved surfaces are claimed measured, no reserve images used in fitting."""
from pathlib import Path
import numpy as np,cv2,json,warnings
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];F=json.loads((R/'missing-landward-tower-fit-private.json').read_text());D=json.loads((R/'missing-landward-tower-training-marks-private.json').read_text());M=json.loads((R/'missing-landward-tower-polygon-masks-private.json').read_text());p={k:np.array(v['point'])for k,v in F.items()};right=p['roofRight']-p['roofLeft'];right[1]=0;right/=np.linalg.norm(right);front=np.cross(right,[0,1,0]);center=p['logoCenter'].copy();towards=C[list(map(int,D))].mean(0)-center;assert front@towards>0
L=p['roofLeft'].copy();RR=p['roofRight'].copy();S0=p['shoulderLeft'].copy();S1=p['shoulderRight'].copy();cf0=center-right*5.6;cf1=center+right*5.6;Y=float(np.mean([S0[1],S1[1]]));roof=float(np.mean([L[1],RR[1]]));baseY=-6.;profile=np.array([S0,L,cf0,cf1,RR,S1]);profile[:,1]=0;backDepth=18.;rear0=S0-front*backDepth;rear1=S1-front*backDepth;rear0[1]=rear1[1]=0;P=np.vstack((profile,[rear1,rear0]));n=len(P)
# Each body panel is a physical quad, with measured shoulder elevations at
# the outside and a distinct narrower raised crown over central panels.
faces=[];roles=[]
def face(a,b,y0,y1,role):
 pts=np.array([a,b,b,a]);pts[:,1]=[y0,y0,y1,y1];faces.append(pts);roles.append(role)
for i in range(n):face(P[i],P[(i+1)%n],baseY,Y,'visible'if i<5 else 'inferred')
for i in range(1,4):face(P[i],P[i+1],Y,roof,'visible')
# Opaque inferred rear crown, top roofs and shoulder ledges keep coherent 3D.
rc0=P[1]-front*11.;rc1=P[4]-front*11.;face(P[4],rc1,Y,roof,'inferred');face(rc1,rc0,Y,roof,'inferred');face(rc0,P[1],Y,roof,'inferred')
cap=np.array([P[1],P[2],P[3],P[4],rc1,rc0]);cap[:,1]=roof;faces.append(cap);roles.append('inferred');cap=np.array(P);cap[:,1]=Y;faces.append(cap);roles.append('inferred')
ims={};mask={}
for k,m in M.items():
 i=int(k);im=cv2.imread(str(R/f'northern-lawn-landward-training{i}-private.jpg'))[...,::-1].astype(np.float32)/255;h,w=im.shape[:2];mm=np.zeros((h,w),np.uint8);poly=np.asarray(m)/2+np.array(D[k]['crop'][:2]);cv2.fillPoly(mm,[np.rint(poly).astype(np.int32)],1);mm=cv2.erode(mm,np.ones((3,3),np.uint8));ims[i]=im;mask[i]=mm
report=[];texDir=R/'missing-landward-tower-native-textures-private';texDir.mkdir(exist_ok=True)
for j,(face,role) in enumerate(zip(faces,roles)):
 if role!='visible':continue
 W=max(24,int(np.ceil(np.linalg.norm(face[1]-face[0])/.30)));H=max(24,int(np.ceil((face[3,1]-face[0,1])/.30)));u,v=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);X=face[0]+u[...,None]*(face[1]-face[0])+v[...,None]*(face[3]-face[0]);normal=np.cross(face[1]-face[0],face[3]-face[0]);normal/=np.linalg.norm(normal);r=[];valid=[]
 for i,im in ims.items():
  q=(X-C[i])@A.T;xy=q[...,:2]/np.maximum(q[...,2,None],1e-6)*K[0,0]+K[:2,2];x,y=xy.transpose(2,0,1);a=cv2.remap(im,x.astype(np.float32),y.astype(np.float32),cv2.INTER_LINEAR);ok=(cv2.remap(mask[i],x.astype(np.float32),y.astype(np.float32),cv2.INTER_NEAREST)>0)&(q[...,2]>0);r.append(a);valid.append(ok)
 rs=np.asarray(r);vv=np.asarray(valid);agree=np.zeros(vv.shape,bool)
 for a in range(len(rs)):
  for b in range(a+1,len(rs)):
   ok=vv[a]&vv[b]&(abs(rs[a]-rs[b]).mean(-1)<.11);agree[a]|=ok;agree[b]|=ok
 cons=agree.sum(0)>=2;cons=cv2.morphologyEx(cons.astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8))>0;cons&=(agree.sum(0)>=2)
 with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);rgb=np.nanmedian(np.where(agree[...,None],rs,np.nan),axis=0)
 rgba=np.zeros((H,W,4),np.float32);rgba[...,:3]=np.nan_to_num(rgb,nan=.47);rgba[...,3]=cons;raster=np.uint8(np.clip(rgba[::-1,:,[2,1,0,3]]*255+.5,0,255));cv2.imwrite(str(texDir/f'panel{j}.png'),raster);report.append({'panel':j,'dimensions':[W,H],'twoViewTexels':int(cons.sum()),'threePlusViewTexels':int((cons&(agree.sum(0)>=3)).sum())})
assert sum(x['twoViewTexels']for x in report)>100
(R/'missing-landward-tower-geometric-panels-private.json').write_text(json.dumps({'faces':[x.tolist()for x in faces],'roles':roles,'roof':roof,'base':baseY},indent=2));pub={'trainingPhotos':len(ims),'physicalPanels':len(faces),'visibleTexturedPanels':len(report),'observedTexels':sum(x['twoViewTexels']for x in report),'panels':report,'limits':'Triangulated upper shoulder and roof anchors; faceted front central glass width, hidden body and rear/caps inferred, approximate base height. Multi-view source masks and consistent appearance only; no source color claimed calibrated albedo. Reserve photos excluded.'};print(pub,flush=True);(R/'missing-landward-tower-panels-public.json').write_text(json.dumps(pub,indent=2))
