"""Reproject native training panoramas directly toward exact old generic fixture volumes.
The target can be outside the forward training reference crop. Review independently
visible source discrepancies, preserving original full source and allowing no deletes.
"""
import io,json,zipfile,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
cv2.setNumThreads(1);R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');base=Path('restore/native-route');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];C=json.loads((R/'original-corridor-middle-foreground-train-cameras-private.json').read_text());I=json.loads((R/'original-corridor-middle-legacy-lamp-source-projections-private.json').read_text());B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);native={}
for path in sorted(base.glob('*train*.zip')):
 z=zipfile.ZipFile(path);m=json.loads(z.read('manifest.json'));assert m['role']=='train'
 for q in m['images']:
  assert q['role']=='train';native[str(q['id'])]=z
assert set(native)=={str(q['id']) for q in poses if q['role']=='train'};W=H=512;f=550.;u,v=np.meshgrid(np.arange(W,dtype=np.float32)+.5,np.arange(H,dtype=np.float32)+.5);grid=np.stack([(u-W/2)/f,(v-H/2)/f,np.ones_like(u)],-1);results=[];S=Image.new('RGB',(4*260,len(I)*280),'#333');draw=ImageDraw.Draw(S)
for j,q in enumerate(I):
 a=np.array(q['center']);top=a[2]+q['extent'][2]/2;focus=np.array([a[0],a[1],top-.325]);r=.24;V=np.array([[a[0]+x*r,a[1]+y*r,z]for x in (-1,1) for y in (-1,1) for z in (top-.65,top)]);closest=[]
 for c in C:
  row=c['row'];assert c['part']=='train';p=B@np.asarray(c['cameraLocalM']);dist=np.linalg.norm(p-focus)
  if 3<dist<20:closest.append((dist,c,p))
 closest.sort(key=lambda x:x[0]);views=[]
 for k,(dist,c,p) in enumerate(closest[:4]):
  row=c['row'];po=poses[row];id=str(po['id']);assert po['role']=='train';z=(focus-p)@B;z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]).astype(np.float32);rays=grid@A;rays/=np.linalg.norm(rays,axis=-1,keepdims=True);local=rays@np.asarray(po['rotationCameraToWorld'],np.float32);theta=np.arctan2(-local[...,0],local[...,2]);el=np.arcsin(np.clip(local[...,1],-1,1));u0=(theta/(2*np.pi)+.5)%1;v0=.5-el/np.pi;im=cv2.imdecode(np.frombuffer(native[id].read(id+'.jpg'),np.uint8),cv2.IMREAD_COLOR);crop=cv2.remap(im,(u0*im.shape[1]-.5).astype(np.float32),np.clip(v0*im.shape[0]-.5,0,im.shape[0]-1).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);del im;P=(V-p)@B@A.T;px=np.array([W/2,H/2])+f*P[:,:2]/P[:,2:];lo=px.min(0);hi=px.max(0);img=Image.fromarray(crop[...,::-1]);d=ImageDraw.Draw(img);d.rectangle((*lo,*hi),outline='#39ff7c',width=4);img=img.resize((256,256));S.paste(img,(k*260,j*280+20));draw.text((k*260+4,j*280+3),f'{q["name"].split("lamp ")[-1]} train {row}',fill='white');views.append(dict(row=row,distanceM=float(dist),targetBounds=[*lo.tolist(),*hi.tolist()],cameraFrame=A.tolist(),cropResolution=[W,H],focalPx=f))
 results.append(dict(name=q['name'],station=q['station'],center=q['center'],extent=q['extent'],meshVertices=q['meshVertices'],topHeightAboveDeck=q['topHeightAboveDeck'],sourceViews=views))
(R/'original-corridor-middle-legacy-lamp-native-projections-private.json').write_text(json.dumps(results,indent=2));S.save(R/'original-corridor-middle-legacy-lamp-native-projections-private.jpg',quality=94);print('fixture groups',len(results),'native training projections',sum(len(q['sourceViews'])for q in results),flush=True)
