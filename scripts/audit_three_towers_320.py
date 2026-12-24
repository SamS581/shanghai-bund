"""Train-only photographic alignment audit for the three major Pudong
skyscrapers, using original 360° captures and existing parametric proxies."""
import json,cv2,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from landmark_depth_proxies import mesh
cv2.setNumThreads(1);P,F=mesh();axes=np.array([[1446.49533333,462.26766667],[1607.05285714,347.28857143],[1453.86185185,271.00222222]])
dist=np.linalg.norm(P[:,None,[0,2]]-axes[None,:,:],axis=2);groups=np.argmin(dist,axis=1);use=dist.min(1)<110
faces=[F[(groups[F]==i).all(1)&use[F].all(1)] for i in range(3)]
poses=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);out=Path('three-towers-320');out.mkdir(exist_ok=True);records=[]
for j,k in enumerate(np.linspace(0,len(poses)-1,6).astype(int)):
 q=poses[k];C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld'])
 with Image.open('full-originals/'+q['id']+'.jpg') as im:
  W,H=im.size;v=(P-C)@Q;n=np.linalg.norm(v,axis=1);u=(np.arctan2(v[:,0],-v[:,2])%(2*np.pi))*W/(2*np.pi)-.5;y=(.5-np.arcsin(np.clip(v[:,1]/n,-1,1))/np.pi)*H-.5;cx=np.median(u[use]);u=(u-cx+W/2)%W-W/2+cx;uv=np.stack([u,y],1);x0=int(uv[use,0].min())-80;x1=int(uv[use,0].max())+80;y0=max(0,int(uv[use,1].min())-40);y1=min(H,int(uv[use,1].max())+20)
  xx=np.arange(x0,x1)%W;I=np.array(im.convert('RGB'))[y0:y1][:,xx].copy()
 coords=np.rint(uv-[x0,y0]).astype('i4');overlay=I.copy()
 for i,tr in enumerate(faces):
  mask=np.zeros(I.shape[:2],'u1')
  for t in tr:cv2.fillConvexPoly(mask,coords[t],255)
  contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(overlay,contours,-1,[(255,55,55),(75,255,75),(90,180,255)][i],2)
 Image.fromarray(I).save(out/f'train-{j}.jpg',quality=95);Image.fromarray(overlay).save(out/f'train-{j}-overlay.jpg',quality=95);records.append({'trainOrdinal':int(k),'photoId':q['id'],'crop':[x0,y0,x1,y1],'size':[W,H]})
(out/'crop-records.json').write_text(json.dumps(records,indent=2));w,h=350,560;grid=Image.new('RGB',(w*3,h*2),'#242424');D=ImageDraw.Draw(grid)
for j in range(6):
 im=Image.open(out/f'train-{j}-overlay.jpg');im.thumbnail((w-10,h-30));x=j%3*w;y=j//3*h;grid.paste(im,(x+(w-im.width)//2,y+24));D.text((x+5,y+4),f'Train {j}: red Shanghai / green SWFC / blue Jin Mao',fill='white')
grid.save(out/'audit.jpg',quality=92)
