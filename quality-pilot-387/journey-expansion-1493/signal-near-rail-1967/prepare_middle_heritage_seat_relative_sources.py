"""Use fixed frozen geometry only to aim at actual held panorama sector.
No changed source camera pose, no fit or projected model overlay."""
import io,json,zipfile,sys,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
N=json.load((P/'nearfield-seat-wall-exact-native-meshes-private.json').open());vertices=np.array(N['objects'][0]['vertices']);target=vertices.mean(0);role=sys.argv[1];rows=[73,74,75,86,87,88] if role=='train' else [61,92,95]
Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses']
W,H=1000,700;F=570.;cx,cy=W/2,H/2;x,y=np.meshgrid((np.arange(W)+.5-cx)/F,(np.arange(H)+.5-cy)/F);v=np.stack([x,y,np.ones_like(x)],-1)
cams=[];out=Image.new('RGB',(1000,220*len(rows)))
for j,row in enumerate(rows):
 p=poses[row];assert p['role']==role;O=B@np.array(p['cameraLocalM']);fwd=target-O;fwd/=np.linalg.norm(fwd);right=np.cross(fwd,[0,0,1]);right/=np.linalg.norm(right);down=np.cross(fwd,right);A=np.array([right,down,fwd]);ray=v@A;ray/=np.linalg.norm(ray,axis=-1)[...,None];ray=ray@B
 l=ray@np.array(p['rotationCameraToWorld']);theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{p["id"]}-rgb.webp'))).convert('RGB'));h,w=im.shape[:2];coords=[(.5-e/np.pi)*h-.5,((theta/(2*np.pi)+.5)%1)*w-.5];col=np.stack([map_coordinates(im[...,k],coords,order=1,mode='wrap')for k in range(3)],-1);z=Image.fromarray(col.astype(np.uint8));z.save(P/f'nearfield-wall-relative-{row}-{role}-private.jpg',quality=95)
 # Full target crop y240-460, no model overlay, only fixed pixel coordinate grid.
 a=z.crop((0,240,1000,460));d=ImageDraw.Draw(a)
 for X in range(0,1000,50):d.line((X,0,X,220),fill=(60,220,200));d.text((X+1,0),str(X),fill='white',stroke_width=1,stroke_fill='black')
 for Y in range(260,460,20):d.line((0,Y-240,1000,Y-240),fill=(60,220,200));d.text((0,Y-240),str(Y),fill='white',stroke_width=1,stroke_fill='black')
 d.text((920,0),str(row),fill='white',stroke_width=2,stroke_fill='black');out.paste(a,(0,j*220));cams.append(dict(row=row,role=role,cameraLocalM=p['cameraLocalM'],nativeFrame=A.tolist(),focal=F,principal=[cx,cy],size=[W,H]))
out.save(P/f'nearfield-wall-relative-{role}-grid-private.jpg',quality=95);(P/f'nearfield-wall-relative-{role}-cameras-private.json').write_text(json.dumps(cams,indent=2))
