"""Measure actual South-facing Customs clock center from multiple training
panoramas; threshold only hand-bounded dial regions and use ellipse geometry.
New South face point independent of existing East clock fit."""
import cv2,numpy as np,json
from PIL import Image,ImageDraw
from pathlib import Path
cv2.setNumThreads(1)
p=Path('quality-pilot-387/customs-south-clock-592');D={q['key']:q for q in json.load(open(p/'manifest.json'))['sources']}
# approximate dial centers from actual crop, tightly bounded. Left dial is
# South, right East in these southeast camera views.
M={155:(575.5,596.5,17,25),175:(575.5,595,19,25),205:(579,594,17,21),235:(581,592.5,16,18),265:(583.5,592.5,14,17),285:(584,592.5,14,17)}
C=[];V=[];rows=[]
for z,(x,y,rx,ry) in M.items():
 q=D[f'view-{z}'];A=np.asarray(Image.open(p/f'view-{z}.jpg').convert('RGB'));x0=int(x-rx);x1=int(x+rx+1);y0=int(y-ry);y1=int(y+ry+1);a=A[y0:y1,x0:x1];k=((a[:,:,0]>170)&(a[:,:,1]>155)&(a[:,:,2]>45)).astype('u1');k=cv2.morphologyEx(k,cv2.MORPH_CLOSE,np.ones((3,3),'u1'))
 contours,_=cv2.findContours(k,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);ct=max(contours,key=cv2.contourArea);assert len(ct)>=8
 (u,v),(w0,h0),ang=cv2.fitEllipse(ct);pos=np.array([x0+u,y0+v]);assert np.linalg.norm(pos-[x,y])<9,(z,pos,x,y)
 R=np.array(q['rotationWorldToCamera']);W,H=q['imageSize'];fx,fy,cx,cy=np.array(q['intrinsicsNormalized'])*[W,H,W,H];ray=np.array([(pos[0]+.5-cx)/fx,(pos[1]+.5-cy)/fy,1])@R;ray/=np.linalg.norm(ray);C.append(q['cameraWorldM']);V.append(ray);rows.append({'z':z,'centerPx':pos.tolist(),'ellipseAxesPx':[float(w0),float(h0)],'ellipseAngle':float(ang),'cropPx':[x0,y0,x1,y1]})
C=np.array(C);V=np.array(V)
def solve(ids):
 M=np.eye(3)-V[ids,:,None]*V[ids,None,:];return np.linalg.solve(M.sum(0),(M@C[ids,:,None]).sum(0).ravel())
X=solve(np.arange(len(C)))
def err(X,row,i):
 q=D[f'view-{row["z"]}'];v=np.array(q['rotationWorldToCamera'])@(X-C[i]);W,H=q['imageSize'];fx,fy,cx,cy=np.array(q['intrinsicsNormalized'])*[W,H,W,H];u=v[:2]/v[2]*[fx,fy]+[cx,cy]-.5;return float(np.linalg.norm(u-row['centerPx']))
e=[err(X,r,i) for i,r in enumerate(rows)];loo=[solve(np.array([j for j in range(len(C)) if j!=i])) for i in range(len(C))];le=[err(a,r,i) for i,(a,r) in enumerate(zip(loo,rows))]
rep={'worldM':X.tolist(),'trainingViews':len(rows),'medianFitPx':float(np.median(e)),'medianLeaveOneOutPx':float(np.median(le)),'maxLeaveOneOutWorldM':float(max(np.linalg.norm(a-X) for a in loo)),'fitErrorsPx':e,'looErrorsPx':le,'observations':rows,'limits':'Bright dial ellipse centroid from actual independent training camera rays; accuracy limited by lens/bright bloom and viewing angle. No heldout fit.'}
(p/'south-clock-fit-private.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
