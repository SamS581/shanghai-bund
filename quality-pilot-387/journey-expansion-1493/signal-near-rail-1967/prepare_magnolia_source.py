"""Exact mapped Sinar Mas office tower reference and fixed virtual crops.
Architect official 319.50m/66 stories; public map footprint 320m. These are
source-only visual references, no architect photography embedded."""
import io,json,zipfile,sys,math,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
from osgeo import ogr
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);origin=np.array([121.48613,31.2397]);scale=np.array([111320*math.cos(math.radians(origin[1])),111125]);recs=[q for f in P.glob('overture-building-*-public-wkb.json')for q in json.load(f.open())['features']if any(s.get('record_id')=='w442978949@7'for s in q.get('sources',[]))];assert len(recs)==1;rec=recs[0];g=ogr.CreateGeometryFromWkb(bytes.fromhex(rec['geometry']));ring=g.GetGeometryRef(0);v=(np.array(ring.GetPoints())[:,:2]-origin)*scale;target=np.r_[v[:-1].mean(0),160.]
Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];role=sys.argv[1];rows=[i for i in range(30,135,5)if poses[i]['role']==role]if role=='train'else[i for i in range(30,136)if poses[i]['role']==role];W,H=1000,800;F=1500.;cx,cy=W/2,H/2;x,y=np.meshgrid((np.arange(W)+.5-cx)/F,(np.arange(H)+.5-cy)/F);ray0=np.stack([x,y,np.ones_like(x)],-1);cams=[]
for row in rows:
 p=poses[row];assert p['role']==role;O=B@np.array(p['cameraLocalM']);fwd=target-O;fwd/=np.linalg.norm(fwd);right=np.cross(fwd,[0,0,1]);right/=np.linalg.norm(right);down=np.cross(fwd,right);A=np.array([right,down,fwd]);ray=ray0@A;ray/=np.linalg.norm(ray,axis=-1)[...,None];ray=ray@B;l=ray@np.array(p['rotationCameraToWorld']);theta=np.arctan2(-l[...,0],l[...,2]);e=np.arcsin(np.clip(l[...,1],-1,1));im=np.asarray(Image.open(io.BytesIO(Z.read(f'{role}/{p["id"]}-rgb.webp'))).convert('RGB'));h,w=im.shape[:2];coords=[(.5-e/np.pi)*h-.5,((theta/(2*np.pi)+.5)%1)*w-.5];col=np.stack([map_coordinates(im[...,k],coords,order=1,mode='wrap')for k in range(3)],-1);z=Image.fromarray(col.astype(np.uint8));z.save(P/f'magnolia-{row}-{role}-private.jpg',quality=95);cams.append(dict(row=row,role=role,cameraLocalM=p['cameraLocalM'],nativeFrame=A.tolist(),focal=F,principal=[cx,cy],size=[W,H]))
(P/f'magnolia-{role}-cameras-private.json').write_text(json.dumps(cams,indent=2));(P/'magnolia-public-map-native-private.json').write_text(json.dumps(dict(record=rec,footprintNativeXY=v.tolist(),officialHeightM=319.5,officialStories=66,officialSource='https://www.som.com/projects/sinar-mas-centre-formerly-white-magnolia-plaza/',limits='Exact public mapped footprint projected to existing native frame. Official height above actual site ground, native datum separate. No geometry change.'),indent=2))
for j in range(0,len(rows),6):
 out=Image.new('RGB',(1200,800))
 for i,row in enumerate(rows[j:j+6]):
  z=Image.open(P/f'magnolia-{row}-{role}-private.jpg').crop((300,100,700,700)).resize((200,300));d=ImageDraw.Draw(z);d.text((5,5),str(row),fill='white',stroke_width=1,stroke_fill='black');out.paste(z,((i%6)*200,0))
 out=out.crop((0,0,1200,300));out.save(P/f'magnolia-{role}-contact-{j//6}-private.jpg',quality=95)
