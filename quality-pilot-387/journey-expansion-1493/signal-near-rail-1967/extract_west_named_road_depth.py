"""Recover authorized original measured stereo static road/sidewalk depths.
Use exact public named road/crossing as bounded search prior, not map height."""
import json,zipfile,io,math,numpy as np
from pathlib import Path
from PIL import Image
from osgeo import ogr
P=Path.cwd();B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);O=np.array([121.48613,31.2397]);S=np.array([111320*math.cos(math.radians(O[1])),111125])
D=json.load((P/'overture-segment-00121-public-wkb.json').open());ids=['c8e10922-8b9d-4fe8-b858-dcfd82f27ab6','db805d32-c387-4bd3-a16a-dbdc15062fd6'];lines=[]
for r in D['features']:
 if r['id'] in ids:
  g=ogr.CreateGeometryFromWkb(bytes.fromhex(r['geometry']));v=(np.asarray(g.GetPoints())[:,:2]-O)*S;lines.append(v)
assert len(lines)==2
def distance(xy,lines):
 out=np.full(len(xy),np.inf)
 for v in lines:
  for a,b in zip(v[:-1],v[1:]):
   d=b-a;t=np.clip((xy-a)@d/(d@d),0,1);out=np.minimum(out,np.linalg.norm(xy-(a+t[:,None]*d),axis=1))
 return out
Z=zipfile.ZipFile(P/'restore/Bund-490m-Prepared-Capture-Checkpoint.zip');poses=json.loads(Z.read('poses.json'))['poses'];rows=[i for i in range(65,97)if poses[i]['role']=='train'];all=[]
for row in rows:
 p=poses[row];d=np.load(io.BytesIO(Z.read(f'depth/{p["id"]}.npz')));h,w=d['shape'];y,x=np.divmod(d['index'],w);theta=((x+.5)/w-.5)*2*np.pi;e=(.5-(y+.5)/h)*np.pi
 l=np.stack([-np.sin(theta)*np.cos(e),np.sin(e),np.cos(theta)*np.cos(e)],-1);r=l@np.asarray(p['rotationCameraToWorld']).T;W=(np.asarray(p['cameraLocalM'])+r*d['depth'][:,None])@B.T
 lab=np.asarray(Image.open(io.BytesIO(Z.read(f'train/{p["id"]}-labels.png'))));lh,lw=lab.shape;classes=lab[np.clip(((y+.5)/h*lh).astype(int),0,lh-1),np.clip(((x+.5)/w*lw).astype(int),0,lw-1)]
 gate=np.isin(classes,(0,1))&(d['agree']>=2)&(d['depth']>20)&(d['depth']<100)&(W[:,1]>-100)&(W[:,1]<-32)&(W[:,2]>-12)&(W[:,2]<3)&(W[:,0]>-62)&(W[:,0]<-13)
 a=W[gate];b=classes[gate];dc=distance(a[:,:2],lines);keep=dc<13;a=a[keep];b=b[keep];ag=d['agree'][gate][keep];dist=d['depth'][gate][keep]
 if len(a):all.append(np.c_[a,np.full(len(a),row),b,ag,dist]);print(row,len(a),'road',sum(b==0),'z5/50/95',np.round(np.percentile(a[:,2],[5,50,95]),2))
A=np.concatenate(all) if all else np.empty((0,7));np.savez_compressed(P/'west-named-road-measured-depth-private.npz',points=A,columns=np.array(['x','y','z','row','semantic','agree','depth']))
print('total',len(A),'road',sum(A[:,4]==0),'sidewalk',sum(A[:,4]==1))
