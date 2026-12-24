"""Audit projection of calibrated dusk tower into separately calibrated
actual day/night training crops; no heldout images or new pose fitting."""
import json,ctypes
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1);data=np.load('pearl-313/pearl-model.npz');P=data['vertices'];F=np.ascontiguousarray(data['triangles'],'u4')
lib=ctypes.CDLL('/tmp/raster_landmark_312.so');lib.render_color.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
out=Path('alternate-pearl-316-private');out.mkdir(exist_ok=True);records=[]
for mode,root in [('day',Path('daypearl-306-private')),('night',Path('nightpearl-private'))]:
 m=json.load(open(root/'manifest.json'));O=np.array(m['worldOriginM']);rows=[q for q in m['views'] if q['role']=='train'];tiles=[]
 for i,q in enumerate(rows):
  C=np.array(q['cameraWorldM']);R=Rotation.from_quat(np.array(q['quatWXYZ'])[[1,2,3,0]]).as_matrix();K=np.array(q['K']);W,H=q['size'];pc=(P-O)@R.T+np.array(q['translation']);d=pc[:,2];valid=d>0
  if valid.mean()<.9:continue
  uv=pc[:,:2]/np.maximum(d[:,None],1e-8)*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
  if not ((uv[:,0]>0)&(uv[:,0]<W)&(uv[:,1]>0)&(uv[:,1]<H)&valid).any():continue
  x0=max(0,int(np.floor(uv[:,0].min()))-30);x1=min(W,int(np.ceil(uv[:,0].max()))+31);y0=max(0,int(np.floor(uv[:,1].min()))-30);y1=min(H,int(np.ceil(uv[:,1].max()))+31)
  if x1<=x0 or y1<=y0:continue
  pp=np.ascontiguousarray(np.column_stack([uv-[x0,y0],d]),'f4');z=np.full((y1-y0,x1-x0),np.inf,'f4');col=np.zeros((*z.shape,3),'f4');rgb0=np.ones_like(P);lib.render_color(pp.ctypes.data,rgb0.ctypes.data,F.ctypes.data,len(F),x1-x0,y1-y0,z.ctypes.data,col.ctypes.data)
  path=root/'train/images'/q['name'];I=np.asarray(Image.open(path).convert('RGB'))[y0:y1,x0:x1].copy()
  stem=Path(q['name']).stem;mp=root/'train/masks'/(stem+'.png')
  if not mp.exists():mp=root/'train/masks'/(q['name']+'.png')
  mask=np.asarray(Image.open(mp).convert('L'))[y0:y1,x0:x1]>200
  hit=np.isfinite(z);support=hit&mask
  contours,_=cv2.findContours(hit.astype('u1'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(I,contours,-1,(80,255,80),1)
  if hit.sum()<60:continue
  rec={'mode':mode,'ordinal':i,'sourceName':q['name'],'crop':[x0,y0,x1,y1],'towerPixels':int(hit.sum()),'maskSupported':int(support.sum())};records.append(rec);tiles.append((i,I,rec))
 if tiles:
  w=180;h=285;sheet=Image.new('RGB',(w*6,h*((len(tiles)+5)//6)),(32,32,32));D=ImageDraw.Draw(sheet)
  for j,(i,I,r) in enumerate(tiles):
   patch=Image.fromarray(I);patch.thumbnail((w-6,h-36));x=(j%6)*w;y=(j//6)*h;sheet.paste(patch,(x+(w-patch.width)//2,y+30));D.text((x+5,y+5),f'{mode} {i} — {r["maskSupported"]}/{r["towerPixels"]}',fill='white')
  sheet.save(out/(mode+'-audit.jpg'),quality=93)
(out/'source-audit.json').write_text(json.dumps(records,indent=2));print({m:{'visibleViews':sum(r['mode']==m for r in records),'maskSupportedPixels':sum(r['maskSupported'] for r in records if r['mode']==m),'geometryPixels':sum(r['towerPixels'] for r in records if r['mode']==m)} for m in ['day','night']})
