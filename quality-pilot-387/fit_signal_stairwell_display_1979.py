"""Reconstruct the real white logo plaque and luminous blue information
display visible on the roadside stairwell wall. Dusk panorama training
only; exact source row 68 validates, whole 64/66/70 held apart."""
import cv2,numpy as np,json
from scipy.optimize import least_squares
from pathlib import Path
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];F=K[0,0];principal=K[:2,2]
# Native manually bounded feature crops, never whole independent sources.
boxes={
62:{'logo':[804,573,864,618],'display':[799,612,873,654]},
63:{'logo':[724,580,807,642],'display':[713,633,813,682]},
65:{'logo':[743,610,839,679],'display':[730,676,855,744]},
67:{'logo':[1070,749,1201,892],'display':[1048,867,1212,1010]},
68:{'logo':[1334,849,1461,1044],'display':[1318,1000,1474,1200]}}
train=[62,63,65,67];reserve=[68]
# Manually checked corners are used if contour threshold fails; precision
# depends on image scale. Order TL,TR,BR,BL.
manual={
62:{'logo':[[815,584],[856,581],[856,609],[816,611]],'display':[[806,625],[863,620],[865,643],[807,647]]},
63:{'logo':[[739,596],[796,591],[796,628],[741,636]],'display':[[728,652],[807,643],[807,669],[730,680]]},
65:{'logo':[[756,622],[826,617],[827,664],[759,672]],'display':[[742,697],[840,685],[841,718],[745,734]]},
67:{'logo':[[1083,784],[1189,756],[1189,849],[1085,883]],'display':[[1066,935],[1200,880],[1200,945],[1066,1002]]},
68:{'logo':[[1350,909],[1447,860],[1447,976],[1349,1034]],'display':[[1330,1110],[1457,1016],[1457,1096],[1330,1198]]}}
out={};rep=[];mont=[]
for key in ['logo','display']:
 observations={}
 for i,b in boxes.items():
  im=cv2.imread(str(O/f'local-canopy-source{i}-private.jpg'));x,y,X,Y=b[key];crop=im[y:Y,x:X];B,G,R=crop.astype(float).transpose(2,0,1)
  if key=='logo':
   l=(B+G+R)/3;m=(l>max(125,np.quantile(l,.54)))&(abs(B-R)<55)
  else:m=(B>R+32)&(G>R+16)&(B+G>178)
  m=cv2.morphologyEx(np.uint8(m)*255,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  cand=None
  if contours:
   cc=max(contours,key=cv2.contourArea);hull=cv2.convexHull(cc)
   for tol in [.012,.017,.022,.03,.04]:
    v=cv2.approxPolyDP(hull,cv2.arcLength(hull,True)*tol,True).reshape(-1,2)
    if len(v)==4 and cv2.contourArea(v)>((X-x)*(Y-y))*.17:
     v=v.astype(float)+[x,y];ii=np.argsort(v[:,0]);left=v[ii[:2]];right=v[ii[2:]];a=left[np.argsort(left[:,1])];b0=right[np.argsort(right[:,1])];cand=np.array([a[0],b0[0],b0[1],a[1]]);break
  m0=np.array(manual[i][key],float)
  use=cand is not None and np.max(np.linalg.norm(cand-m0,axis=1))<max(6,(X-x)*.16)
  p=cand if use else m0;observations[i]=p
  overlay=im[y:Y,x:X].copy();cv2.polylines(overlay,[np.int32(p-[x,y])],True,(30,240,30),1)
  for k,pt in enumerate(p):cv2.putText(overlay,str(k),tuple(np.int32(pt-[x,y])),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,255),1,cv2.LINE_AA)
  pic=Image.fromarray(overlay[:,:,::-1]);pic.thumbnail((168,190));panel=Image.new('RGB',(180,214),'white');ImageDraw.Draw(panel).text((4,3),f'{key} row{i} '+('contour'if use else'manual'),fill='black');panel.paste(pic,((180-pic.width)//2,23));mont.append(panel)
 # Direct multi-view triangulation per point as initialization.
 Ps=[]
 for j in range(4):
  uv=np.array([observations[i][j]for i in train]);ray=np.c_[(uv-principal)/F,np.ones(len(train))]@A;ray/=np.linalg.norm(ray,axis=1)[:,None];M=np.eye(3)[None]-ray[:,:,None]*ray[:,None,:];P=np.linalg.lstsq(M.sum(0),np.sum(M@C[train,:,None],axis=0)[:,0],rcond=None)[0];Ps.append(P)
 P=np.array(Ps);center=P.mean(0);right=((P[1]-P[0])+(P[2]-P[3]))*.5;right[1]=0;w0=np.linalg.norm(right);angle=np.arctan2(right[2],right[0]);h0=(P[:2,1].mean()-P[2:,1].mean());assert h0>0 and w0>0
 def geom(q):
  c=q[:3];v=np.array([np.cos(q[3]),0,np.sin(q[3])]);up=np.array([0,1,0]);w,h=q[4:];return np.array([c-v*w/2+up*h/2,c+v*w/2+up*h/2,c+v*w/2-up*h/2,c-v*w/2-up*h/2])
 def project(p,i):
  a=(p-C[i])@A.T;return a[:,:2]/a[:,2,None]*F+principal
 base=np.r_[center,angle,w0,h0];lo=np.r_[center-2,angle-.7,.20,.12];hi=np.r_[center+2,angle+.7,2.5,1.75];base=np.maximum(lo+1e-5,np.minimum(hi-1e-5,base))
 x=least_squares(lambda q:np.concatenate([(project(geom(q),i)-observations[i]).ravel()for i in train]),base,bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=250).x;P=geom(x);errors={i:np.linalg.norm(project(P,i)-observations[i],axis=1).tolist()for i in train+reserve}
 rec={'feature':key,'widthM':float(x[4]),'heightM':float(x[5]),'medianFitErrorPx':float(np.median([v for i in train for v in errors[i]])),'reservedSource68MedianPx':float(np.median(errors[68])),'sourceErrors':errors}
 # Rectify high native actual color from two separated training views.
 texW=640 if key=='display' else 512;texH=int(np.clip(texW*x[5]/x[4],100,640));dst=np.float32([[0,0],[texW-1,0],[texW-1,texH-1],[0,texH-1]])
 colors=[]
 for i in [65,67]:
  im=cv2.imread(str(O/f'local-canopy-source{i}-private.jpg'));H=cv2.getPerspectiveTransform(np.float32(observations[i]),dst);colors.append(cv2.warpPerspective(im,H,(texW,texH),flags=cv2.INTER_CUBIC))
 # Choose higher native source resolution fully visible row67. Earlier
 # view independently validates appearance, not blended ghosted text.
 cv2.imwrite(str(O/f'stairwell-actual-{key}-native-private.png'),colors[1])
 cv2.imwrite(str(O/f'stairwell-actual-{key}-training65-private.png'),colors[0])
 out[key]={'worldCorners':P.tolist(),'center':x[:3].tolist(),'widthM':float(x[4]),'heightM':float(x[5]),'angle':float(x[3]),'observations':{str(i):observations[i].tolist() for i in observations}}
 rep.append(rec);print(rec,flush=True)
p=Image.new('RGB',(900,428),'white')
for k,im in enumerate(mont):p.paste(im,(k%5*180,k//5*214))
p.save(O/'stairwell-actual-display-source-corners-private.jpg',quality=94)
(O/'stairwell-actual-display-geometry-private.json').write_text(json.dumps(out,indent=2));(O/'stairwell-actual-display-geometry-public.json').write_text(json.dumps({'limits':'Actual surveyed panorama crops, direct planar rectangular source corner fit using four training cameras and separate fifth camera. Actual texture rectified from training source only. Source 64/66/70 excluded entirely. Real world fixture location and visible reference geometry; no final scene selection yet.','features':rep},indent=2))
