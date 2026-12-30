"""Existing authorized panorama source crop of exact public named historic No.14 facade.
No source view calibration change; virtual crop aimed at public mapped facade."""
import io,json,zipfile,sys,math,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
from osgeo import ogr
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);origin=np.array([121.48613,31.2397]);scale=np.array([111320*math.cos(math.radians(origin[1])),111125])
recs=[q for f in P.glob('overture-building-*-public-wkb.json')for q in json.load(f.open())['features']if q['id']=='930b1722-187d-4727-ad8b-303698ad37ee'];assert len(recs)==1;rec=recs[0];g=ogr.CreateGeometryFromWkb(bytes.fromhex(rec['geometry']));ring=g.GetGeometryRef(0);v=(np.array(ring.GetPoints())[:,:2]-origin)*scale;target=np.array([v[:,0].max(),np.mean(v[:,1]),14.])
Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];role=sys.argv[1];rows=[81,82,83,84,86,87,88,89,90,91] if role=='train' else [85,92,95]
W,H=1400,1000;F=1200.;cx,cy=W/2,H/2;x,y=np.meshgrid((np.arange(W)+.5-cx)/F,(np.arange(H)+.5-cy)/F);ray0=np.stack([x,y,np.ones_like(x)],-1);cams=[]
for row in rows:
 p=poses[row];assert p['role']==role;O=B@np.array(p['cameraLocalM']);fwd=target-O;fwd/=np.linalg.norm(fwd);right=np.cross(fwd,[0,0,1]);right/=np.linalg.norm(right);down=np.cross(fwd,right);A=np.array([right,down,fwd]);ray=ray0@A;ray/=np.linalg.norm(ray,axis=-1)[...,None];ray=ray@B;l=ray@np.array(p['rotationCameraToWorld']);theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{p["id"]}-rgb.webp'))).convert('RGB'));h,w=im.shape[:2];coords=[(.5-e/np.pi)*h-.5,((theta/(2*np.pi)+.5)%1)*w-.5];col=np.stack([map_coordinates(im[...,k],coords,order=1,mode='wrap')for k in range(3)],-1);z=Image.fromarray(col.astype(np.uint8));z.save(P/f'west-no14-heritage-{row}-{role}-private.jpg',quality=95);cams.append(dict(row=row,role=role,cameraLocalM=p['cameraLocalM'],nativeFrame=A.tolist(),focal=F,principal=[cx,cy],size=[W,H]))
(P/f'west-no14-heritage-{role}-cameras-private.json').write_text(json.dumps(cams,indent=2))
for j in range(0,len(rows),4):
 out=Image.new('RGB',(1400,1000*((len(rows[j:j+4])+1)//2)//2))
 for i,row in enumerate(rows[j:j+4]):
  z=Image.open(P/f'west-no14-heritage-{row}-{role}-private.jpg').resize((700,500));d=ImageDraw.Draw(z);d.text((10,8),str(row),fill='white',stroke_width=1,stroke_fill='black');out.paste(z,((i%2)*700,(i//2)*500))
 out.save(P/f'west-no14-heritage-{role}-contact-{j//4}-private.jpg',quality=95)
