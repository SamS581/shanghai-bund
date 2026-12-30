"""Project existing authorized training panoramas toward physical west border.
Camera directions fixed from native deck centerline, no held access unless explicit.
No source photo/pose output published."""
from pathlib import Path
import io,json,zipfile,sys,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
D=json.load((R/'original-corridor-third-refined-deck-private.json').open());V=np.array(D['vertices']).reshape(-1,31,3);p=V[160,15]
out=V[160,0]-p;out[2]=0;out/=np.linalg.norm(out);fwd=-out;fwd[2]=-.12;fwd/=np.linalg.norm(fwd);right=np.cross(fwd,[0,0,1]);right/=np.linalg.norm(right);down=np.cross(fwd,right);A=np.array([right,down,fwd])
Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses']
role=sys.argv[1] if len(sys.argv)>1 else 'train';rows=[76,77,78,80,81,82,83,84] if role=='train' else [72,79,85]
W,H=1000,700;F=570.;cx,cy=W/2,H/2
x,y=np.meshgrid((np.arange(W)+.5-cx)/F,(np.arange(H)+.5-cy)/F);ray=np.stack([x,y,np.ones_like(x)],-1)@A;ray/=np.linalg.norm(ray,axis=-1)[...,None];ray=ray@B
sheet=Image.new('RGB',(1000,350*((len(rows)+1)//2)));cams=[]
for j,row in enumerate(rows):
 q=poses[row];assert q['role']==role
 l=ray@np.array(q['rotationCameraToWorld']);theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1))
 im=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{q["id"]}-rgb.webp'))).convert('RGB'))
 h,w=im.shape[:2];coords=[(.5-e/np.pi)*h-.5,((theta/(2*np.pi)+.5)%1)*w-.5]
 col=np.stack([map_coordinates(im[...,k],coords,order=1,mode='wrap')for k in range(3)],-1)
 z=Image.fromarray(col.astype(np.uint8));z.save(P/f'nearfield-heritage-{row}-{role}-private.jpg',quality=95);z=z.resize((500,350));d=ImageDraw.Draw(z);d.text((8,8),str(row),fill='white',stroke_width=2,stroke_fill='black');sheet.paste(z,((j%2)*500,(j//2)*350))
 cams.append(dict(row=row,role=role,cameraLocalM=q['cameraLocalM'],nativeFrame=A.tolist(),focal=F,principal=[cx,cy],size=[W,H]))
sheet.save(P/f'nearfield-heritage-{role}-contact-private.jpg',quality=95);(P/f'nearfield-heritage-{role}-cameras-private.json').write_text(json.dumps(cams,indent=2))
