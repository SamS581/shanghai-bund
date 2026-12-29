"""Target a specific bowed rail bay in nearby native panoramic sources.
Training and reserved-photo evaluation are separate; camera aim uses the prior
physical rail and never the withheld appearance. No camera or source fit changes.
"""
import io,json,zipfile,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
cv2.setNumThreads(1);R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');base=Path('restore/native-route');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];M=json.loads((R/'original-corridor-middle-rail-bay-target-private.json').read_text());D=json.loads((R/f'original-corridor-{M["region"]}-refined-deck-private.json').read_text());rail=np.array(D['rail']);st=np.linspace(D['stationStart'],D['stationEnd'],len(rail));i=np.argmin(abs(st-M['targetStationM']));focus=rail[i]+[0,0,.97];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);W,H,f=1200,800,850.;x,y=np.meshgrid(np.arange(W,dtype=np.float32)+.5,np.arange(H,dtype=np.float32)+.5);grid=np.stack([(x-W/2)/f,(y-H/2)/f,np.ones_like(x)],-1)
for role in ('train','holdout'):
 rows=M[role+'Rows'];native={};out=[];sheet=Image.new('RGB',(600,len(rows)*415),'#222');draw=ImageDraw.Draw(sheet)
 for file in sorted(base.glob('*'+role+'*.zip')):
  z=zipfile.ZipFile(file);m=json.loads(z.read('manifest.json'));assert m['role']==role
  for q in m['images']:
   assert q['role']==role;native[str(q['id'])]=z
 assert set(native)=={str(q['id'])for q in poses if q['role']==role}
 for j,row in enumerate(rows):
  p=poses[row];assert p['role']==role;O=B@np.asarray(p['cameraLocalM']);z=(focus-O)@B;z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]).astype(np.float32);rays=grid@A;rays/=np.linalg.norm(rays,axis=-1,keepdims=True);r=rays@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));s=(theta/(2*np.pi)+.5)%1;t=.5-el/np.pi;id=str(p['id']);im=cv2.imdecode(np.frombuffer(native[id].read(id+'.jpg'),np.uint8),cv2.IMREAD_COLOR);crop=cv2.remap(im,(s*im.shape[1]-.5).astype(np.float32),np.clip(t*im.shape[0]-.5,0,im.shape[0]-1).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);cv2.imwrite(str(R/f'original-corridor-middle-rail-bay-{row}-{role}-source-private.jpg'),crop,[cv2.IMWRITE_JPEG_QUALITY,97]);out.append(dict(row=row,part=role,cameraLocalM=p['cameraLocalM'],cameraFrame=A.tolist(),focalPx=f,principal=[W/2,H/2],resolution=[W,H]));sheet.paste(Image.fromarray(crop[...,::-1]).resize((600,400)),(0,j*415+15));draw.text((5,j*415+2),f'{role} {row} targeted rail bay',fill='white')
 (R/f'original-corridor-middle-rail-bay-{role}-cameras-private.json').write_text(json.dumps(out,indent=2));sheet.save(R/f'original-corridor-middle-rail-bay-{role}-sheet-private.jpg',quality=95)
