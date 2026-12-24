"""Compare old map proxy and training-only feature-calibrated vertical tower on
three wholly withheld panoramas. No fitting to these images."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from landmark_depth_proxies import mesh
cv2.setNumThreads(1)
P,F=mesh();use=(P[:,0]<950)&(P[:,2]>-300)&(P[:,2]<-150);F=F[use[F].all(1)]
m=json.load(open('landmark-projection-311/triangulated.json'));axis=np.median([m[k]['worldM'] for k in ('upperSphere','smallSphere','antennaTip')],axis=0);new=P.copy();new[use,0]+=axis[0]-817.2718;new[use,2]+=axis[2]+218.8545
oldH=[0,95,263,350,468];target=[-5,m['lowerSphere']['worldM'][1],m['upperSphere']['worldM'][1],m['smallSphere']['worldM'][1],m['antennaTip']['worldM'][1]]
new[use,1]=np.interp(P[use,1],oldH,target)
poses=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='holdout'],key=lambda q:q['cameraLocalM'][2])
def project(P,q,W,H):
 C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld']);v=(P-C)@Q;n=np.linalg.norm(v,axis=1);u=np.arctan2(v[:,0],-v[:,2])%(2*np.pi);lat=np.arcsin(np.clip(v[:,1]/n,-1,1))
 return np.stack([u*W/(2*np.pi)-.5,(.5-lat/np.pi)*H-.5],1)
out=Path('landmark-projection-311');w=300;h=460;grid=Image.new('RGB',(w*3,h*3),'#262626');D=ImageDraw.Draw(grid)
for i,k in enumerate([3,12,23]):
 q=poses[k];W,H=4096,2048;old=project(P,q,W,H);cur=project(new,q,W,H)
 cx=np.median(cur[use,0]);x0=int(cx)-112;x1=int(cx)+112;y0=max(0,int(min(old[use,1].min(),cur[use,1].min()))-15);y1=min(H,int(max(old[use,1].max(),cur[use,1].max()))+12)
 with Image.open('full-originals/'+q['id']+'.jpg') as im:I=np.array(im.resize((W,H),Image.Resampling.LANCZOS))
 cols=np.arange(x0,x1)%W;R=I[y0:y1][:,cols].copy()
 for j,(tag,uv,color) in enumerate([('Photograph',None,None),('Before: map proxy',old,(255,60,50)),('After: fitted axis',cur,(50,255,70))]):
  img=R.copy()
  if uv is not None:
   ux=(uv[:,0]-cx+W/2)%W-W/2+cx;coord=np.rint(np.stack([ux-x0,uv[:,1]-y0],1)).astype(np.int32);mask=np.zeros((y1-y0,x1-x0),'u1')
   for tr in F:cv2.fillConvexPoly(mask,coord[tr],255)
   contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(img,contours,-1,color,1)
  tile=Image.fromarray(img);tile.thumbnail((w-6,h-28));x=j*w;y=i*h;grid.paste(tile,(x+(w-tile.width)//2,y+25));D.text((x+5,y+5),tag,fill='white')
grid.save(out/'holdout-before-after.jpg',quality=93)
(Path('landmark-projection-311')/'calibrated-proxy.json').write_text(json.dumps({'axisXZ':[float(axis[0]),float(axis[2])],'oldAxisXZ':[817.2718,-218.8545],'heightKnotsOld':oldH,'heightKnotsNew':target,'limits':'Lateral/vertical correction from 6 training frames, shape profile still parametric. 3 wholly withheld panoramas visual comparison.'},indent=2))
