"""Native-resolution, training-only narrow crops of a missing distant section.
The local aim is provided by an owner-private training mark, never a holdout.
Semantic masks gate static roof and facade features before reciprocal matching.
"""
import io,json,zipfile,numpy as np,cv2
from PIL import Image
from pathlib import Path
cv2.setNumThreads(1)
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');base=Path('restore/native-route');Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];C=json.loads((R/'original-corridor-middle-pudong-train-cameras-private.json').read_text());assert all(q['part']=='train' for q in C)
M=json.loads((R/'original-corridor-middle-left-native-aim-private.json').read_text());a=next(q for q in C if q['row']==M['anchorTrainingRow']);assert poses[a['row']]['role']=='train';native={};all_train=[i for i,q in enumerate(poses) if q['role']=='train'];rows=sorted(set([all_train[j] for j in np.linspace(0,len(all_train)-1,27).round().astype(int)]+[a['row']]));C=[dict(row=i,part='train',cameraLocalM=poses[i]['cameraLocalM']) for i in rows];print('wide training cameras',len(C),flush=True)
for path in sorted(base.glob('*train*.zip')):
 z=zipfile.ZipFile(path);meta=json.loads(z.read('manifest.json'));assert meta['role']=='train'
 for q in meta['images']:
  assert q['role']=='train';native[str(q['id'])]=z
assert set(native)=={str(q['id']) for q in poses if q['role']=='train'}
W,H,f=1600,900,1600.;q=(np.asarray(M['aimPixel'])-np.asarray(a['principal']))/a['focalPx'];z=np.r_[q,1.]@np.asarray(a['cameraFrame']);z/=np.linalg.norm(z);right=np.cross(z,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(z,right);A=np.stack([right,down,z]).astype(np.float32)
x,y=np.meshgrid(np.arange(W,dtype=np.float32)+.5,np.arange(H,dtype=np.float32)+.5);rays=np.stack([(x-W/2)/f,(y-H/2)/f,np.ones_like(x)],-1)@A;rays/=np.linalg.norm(rays,axis=-1,keepdims=True);out=[]
for c in C:
 row=c['row'];p=poses[row];assert p['role']=='train';id=str(p['id']);r=rays@np.asarray(p['rotationCameraToWorld'],np.float32);theta=np.arctan2(-r[...,0],r[...,2]);el=np.arcsin(np.clip(r[...,1],-1,1));s=(theta/(2*np.pi)+.5)%1;t=.5-el/np.pi;im=cv2.imdecode(np.frombuffer(native[id].read(id+'.jpg'),np.uint8),cv2.IMREAD_COLOR);crop=cv2.remap(im,(s*im.shape[1]-.5).astype(np.float32),np.clip(t*im.shape[0]-.5,0,im.shape[0]-1).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP);del im
 labels=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{id}-labels.png'))));h,w=labels.shape;lab=labels[np.clip((t*h).astype(int),0,h-1),np.minimum((s*w).astype(int),w-1)];mask=np.uint8(np.isin(lab,(2,6)))*255;mask=cv2.erode(mask,np.ones((3,3),np.uint8));cv2.imwrite(str(R/f'original-corridor-middle-left-wide-native-{row}-train-source-private.jpg'),crop,[cv2.IMWRITE_JPEG_QUALITY,96]);cv2.imwrite(str(R/f'original-corridor-middle-left-wide-native-{row}-train-mask-private.png'),mask);out.append(dict(row=row,part='train',cameraLocalM=c['cameraLocalM'],cameraFrame=A.tolist(),focalPx=f,principal=[W/2,H/2],resolution=[W,H]));print('training crop',row,int((mask>0).sum()),flush=True)
(R/'original-corridor-middle-left-wide-native-train-cameras-private.json').write_text(json.dumps(out,indent=2))
