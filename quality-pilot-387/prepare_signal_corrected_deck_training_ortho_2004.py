"""Generate source-only orthographic training pavement images at the
source-supported corrected deck elevation, with per-camera coverage masks.
No reserved panorama is accessed by this preparation."""
import numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');J=R.parent;D=json.load(open(R/'south-native-pavement-atlas-private.json'));Q=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C,rot=Q['C'],Q['R'];cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'));center=np.asarray(D['center']);F=np.asarray(D['forward']);U=np.asarray(D['side']);plane=np.asarray(D['plane']);rows=[74,78,80,82,84,85,87];N,H=640,400;X,Y=np.meshgrid(D['startAlong']+(np.arange(N)+.5)/N*D['length'],((np.arange(H)+.5)/H-.5)*D['width']);XY=center+X[...,None]*F+Y[...,None]*U;Z=(XY-center)@plane[:2]+plane[2]+.07;W=np.stack([XY[...,0],Z,-XY[...,1]],-1);out=Image.new('RGB',(960,3*226),'#222');draw=ImageDraw.Draw(out);allv=[];allg=[]
for j,i in enumerate(rows):
 ray=W-C[i];dist=np.linalg.norm(ray,axis=-1);ray/=np.maximum(dist[...,None],1e-8);l=ray@rot[i];theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB')).astype(np.float32)/255;h,w=im.shape[:2];x=(theta/(2*np.pi)+.5)*w-.5;y=np.clip((.5-e/np.pi)*h-.5,0,h-1);p=np.stack([map_coordinates(im[:,:,k],[y,x],order=1,mode='wrap')for k in range(3)],-1);v=p.mean(-1);chrom=p.max(-1)-p.min(-1);good=(ray[...,1]<-.13)&(dist<34)&(dist>2.5)&(chrom<.22)&(v>.15)&(v<.87);allv.append(p.astype(np.float32));allg.append(good);img=Image.fromarray(np.uint8(np.where(good[...,None],p,.08)*255));a=img.resize((320,200));xx=(j%3)*320;yy=(j//3)*226;out.paste(a,(xx,yy+22));draw.text((xx+5,yy+5),f'train {i} (corrected proposed plane)',fill='white')
np.savez_compressed(R/'south-corrected-deck-training-ortho-private.npz',rgb=np.stack(allv),valid=np.stack(allg),rows=np.asarray(rows),x=X[0],y=Y[:,0]);out.save(R/'south-corrected-deck-training-ortho-contact-private.jpg',quality=93)
