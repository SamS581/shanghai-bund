"""Known-pose sparse stereo for lower waterfront terrace surfaces, with
geographic and reprojection checks. KartaView 2017 processed images only.
Use the accepted local camera solution from the previous session; no
pose refitting or false claim of surveyed vertical datum.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from scipy.spatial import cKDTree
p=argparse.ArgumentParser();p.add_argument('frames',type=Path);p.add_argument('report',type=Path);p.add_argument('--plot',type=Path);a=p.parse_args()
cv2.setNumThreads(2)
model=json.loads(Path('data/reconstruction/kartaview-waterfront-alignment.json').read_text())['models'][0]
fit=model['localAlignment'];assert fit['accepted']
cam=model['camera']['1'];f,cx,cy,k=cam['params'];W,H=1000,750;s=W/cam['width'];K=np.array([[s*f,0,s*cx],[0,s*f,s*cy],[0,0,1.]])
D=np.array([k,0,0,0,0]);maps=cv2.initUndistortRectifyMap(K,D,None,K,(W,H),cv2.CV_32FC1)
rows=np.array(json.loads(Path('data/promenade-osm.json').read_text())['rows'])
wall=json.loads(Path('data/reconstruction/kartaview-wall-fit.json').read_text())['plane']
# Broad static-surface search strips; foreground objects filtered geometrically
# and by multi-baseline support, not assumed to be static.
ids=list(range(46,54)); views={}
sift=cv2.SIFT_create(nfeatures=4500,contrastThreshold=.012)
for i in ids:
 v=next(v for v in fit['views'] if v['name']==f'2924414-{i:03}.jpg');C=np.array(v['camera']);F=np.array(v['forward']);U=np.array(v['up']);R=np.array([np.cross(F,U),-U,F]);P=K@np.column_stack((R,-R@C))
 im=cv2.resize(cv2.imread(str(a.frames/v['name'])),(W,H),interpolation=cv2.INTER_AREA);im=cv2.remap(im,*maps,cv2.INTER_LINEAR)
 mask=np.zeros((H,W),np.uint8);mask[500:675,:]=255
 keys,des=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask)
 views[i]=(C,R,P,im,np.array([q.pt for q in keys]),des)
bf=cv2.BFMatcher();cloud=[];pairs=[]
def project(P,xyz):
 q=np.column_stack((xyz,np.ones(len(xyz))))@P.T
 return q[:,:2]/q[:,2,None]
for i in ids:
 for j in ids:
  if not 0<j-i<=2:continue
  C1,R1,P1,im1,q1,d1=views[i];C2,R2,P2,im2,q2,d2=views[j]
  m=[x for x,y in bf.knnMatch(d1,d2,k=2) if x.distance<.77*y.distance]
  if not m:continue
  u=np.array([q1[x.queryIdx] for x in m]);v=np.array([q2[x.trainIdx] for x in m])
  Q=cv2.triangulatePoints(P1,P2,u.T,v.T).T;xyz=Q[:,:3]/Q[:,3,None]
  e=np.maximum(np.linalg.norm(project(P1,xyz)-u,axis=1),np.linalg.norm(project(P2,xyz)-v,axis=1))
  depth1=(xyz-C1)@R1[2];depth2=(xyz-C2)@R2[2]
  z=xyz[:,2];road=np.interp(z,rows[:,0],rows[:,6])+4.8;wallX=wall['slope']*z+wall['intercept']
  use=(e<1.8)&(depth1>2)&(depth2>2)&(xyz[:,1]>-.45)&(xyz[:,1]<2.3)&(xyz[:,0]>road+8)&(xyz[:,0]<wallX-1.5)&(z>140)&(z<230)
  q=xyz[use];pairs.append({'frames':[i,j],'ratioMatches':len(m),'acceptedTerracePoints':len(q),'medianReprojectionPx':float(np.median(e[use])) if len(q) else None});cloud.extend([dict(point=x.tolist(),pair=[i,j]) for x in q])
# Require another pair with a different image to support a point near the
# same location. Repeated stair risers are ambiguous; record rejected points.
if cloud:
 XYZ=np.array([r['point'] for r in cloud]);tree=cKDTree(XYZ)
 for i,r in enumerate(cloud):
  r['crossPairSupport']=any(set(cloud[j]['pair'])!=set(r['pair']) for j in tree.query_ball_point(XYZ[i],.65) if j!=i)
good=[r for r in cloud if r['crossPairSupport']]
report={'source':'© Grab and KartaView Contributors, CC BY-SA 4.0, sequence 2924414','sourceFrames':ids,'datumAssumed':True,'maxReprojectionPx':1.8,'crossPairRadiusM':.65,'pairs':pairs,'points':cloud,'crossPairSupported':len(good),'limits':'Sparse point correspondence only; near repeats and same-network pose errors remain.'}
a.report.write_text(json.dumps(report,indent=2)+'\n')
print('Pairs:',pairs,'supported',len(good),'of',len(cloud))
if good:
 XYZ=np.array([r['point'] for r in good]);print('height quantiles',np.quantile(XYZ[:,1],[0,.1,.25,.5,.75,.9,1]))
 if a.plot:
  from PIL import Image,ImageDraw
  out=Image.new('RGB',(W*2,H*2),'black');draw=ImageDraw.Draw(out)
  for slot,i in enumerate([48,49,50,51]):
   C,R,P,im,*_=views[i];im=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));dd=ImageDraw.Draw(im)
   uv=project(P,XYZ)
   for (x,y),(_,h,_) in zip(uv,XYZ):
    if 0<x<W and 0<y<H:dd.ellipse((x-3,y-3,x+3,y+3),fill=(max(0,min(255,int(h*100))),230,60))
   dd.text((12,12),f'Frame {i}: cross-pair points projected',fill='white');out.paste(im,(slot%2*W,slot//2*H))
  out.thumbnail((1500,1100));out.save(a.plot,quality=92)
