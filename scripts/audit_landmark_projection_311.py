"""Train-only landmark shape projection diagnostic: accurate geometric
parametric tower to replace distorted depth surfaces, only if supported by
independent photograph geometry. Map prior is approximate."""
import json,sys,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from landmark_depth_proxies import mesh
cv2.setNumThreads(1)
P,F=mesh(); use=(P[:,0]<950)&(P[:,2]>-300)&(P[:,2]<-150);F=F[use[F].all(1)]
poses=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2])
def project(P,q,W,H):
 C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld']);v=(P-C)@Q;n=np.linalg.norm(v,axis=1);u=np.arctan2(v[:,0],-v[:,2])%(2*np.pi);lat=np.arcsin(np.clip(v[:,1]/n,-1,1))
 return np.stack([u*W/(2*np.pi)-.5,(.5-lat/np.pi)*H-.5],1)
out=Path('landmark-projection-311');out.mkdir(exist_ok=True)
w=360;h=540;grid=Image.new('RGB',(w*3,h*2),'#262626');D=ImageDraw.Draw(grid)
for i,k in enumerate(np.linspace(0,len(poses)-1,6).astype(int)):
 q=poses[k];lab=np.array(Image.open('capture/train/'+q['id']+'-labels.png'));H,W=lab.shape
 uv=project(P,q,W,H);sub=uv[use];cx,cy=np.median(sub,0);x0=int(cx)-66;x1=int(cx)+66;y0=max(0,int(sub[:,1].min())-18);y1=min(H,int(sub[:,1].max())+18)
 # use wrapped horizontal indices; tower can straddle panorama seam.
 ux=(uv[:,0]-cx+W/2)%W-W/2+cx;coords=np.rint(np.stack([ux-x0,uv[:,1]-y0],1)).astype(np.int32)
 mask=np.zeros((y1-y0,x1-x0),'u1')
 for t in F:cv2.fillConvexPoly(mask,coords[t],255)
 with Image.open('full-originals/'+q['id']+'.jpg') as im:
  im=im.resize((W*2,H*2),Image.Resampling.LANCZOS);I=np.array(im)
 cols=np.arange(2*x0,2*x1)%(W*2);R=I[2*y0:2*y1][:,cols].copy();m=cv2.resize(mask,(R.shape[1],R.shape[0]),interpolation=cv2.INTER_NEAREST)
 contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(R,contours,-1,(255,64,64),1)
 tile=Image.fromarray(R);tile.thumbnail((w-8,h-30));x=(i%3)*w;y=(i//3)*h;grid.paste(tile,(x+(w-tile.width)//2,y+26));D.text((x+8,y+6),f'Train station {k}: mapped tower outline',fill='white');tile.save(out/f'train-{i}.jpg',quality=94)
grid.save(out/'train-projection.jpg',quality=90)
