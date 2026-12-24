"""Private source pose alignment audit for measured dusk 3D buildings.
No holdout colors are used for alignment; public output aggregate counts only."""
from pathlib import Path
import numpy as np, json, cv2, ctypes
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw
cv2.setNumThreads(1)
root=Path('private-night-train');out=Path('night-structure-355');out.mkdir(exist_ok=True)
d=np.load('upper-skyline-327/model.npz');P=np.ascontiguousarray(d['vertices'],'f4');F=np.ascontiguousarray(d['triangles'],'u4');G=d['group'];rgb=np.ascontiguousarray(np.array([[1,.2,.1],[.1,1,.25],[.2,.5,1]],'f4')[G]);lib=ctypes.CDLL('/tmp/raster_landmark_312.so');lib.render_color.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
def raster(P,F,rgb,v):
 W,H=v['size'];R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();C=np.array(v['cameraWorldM']);K=np.array(v['K']);pc=(P-C)@R.T;z=pc[:,2];pr=np.ascontiguousarray(np.column_stack([pc[:,:2]/z[:,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]],z]),'f4');dep=np.full((H,W),np.inf,'f4');col=np.zeros((H,W,3),'f4');lib.render_color(pr.ctypes.data,rgb.ctypes.data,F.ctypes.data,len(F),W,H,dep.ctypes.data,col.ctypes.data);return dep,col,pr
views=json.load(open(root/'manifest.json'))['views'];rows=[];grid=Image.new('RGB',(1200,4*390),'#111111');draw=ImageDraw.Draw(grid)
for j,v in enumerate(views):
 dep,col,pr=raster(P,F,rgb,v);mask=np.isfinite(dep);im=np.asarray(Image.open(root/'train/images'/v['name']).convert('RGB'));lab=np.asarray(Image.open(root/'train/masks'/(v['name']+'.png')))>0;over=im.copy();over[mask]=np.uint8(over[mask]*.55+col[mask]*255*.45);edges=cv2.Canny(np.uint8(mask)*255,50,100)>0;over[edges]=[235,240,110];ys,xs=np.where(mask);box=(max(0,xs.min()-120),max(0,ys.min()-100),min(im.shape[1],xs.max()+100),min(im.shape[0],ys.max()+100));a=Image.fromarray(over).crop(box);a.thumbnail((590,355));x=j%2*600;y=j//2*390;grid.paste(a,(x+(600-a.width)//2,y+23));draw.text((x+5,y+4),f'Training view {j}: projected structure overlay',fill='white');rows.append({'ordinal':j,'geometryPixels':int(mask.sum()),'withinBroadStaticMask':float((mask&lab).sum()/mask.sum())})
grid.save(out/'training-alignment-private.jpg',quality=94);(out/'audit.json').write_text(json.dumps({'views':rows,'geometryVertices':len(P),'trainViews':len(views),'limits':'Broad masks not precise silhouettes. Training images only. Color imagery private.'},indent=2));print(rows)
