"""Independent landmark sanity check for provisional day ground similarity.
Project previously measured dusk lamp shade centers into original day views;
no optimization on the withheld frames and no source texture reuse.
"""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('ground',type=Path);p.add_argument('align',type=Path);p.add_argument('repo',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True)
m=json.load(open(a.dataset/'manifest.json'));r=json.load(open(a.repo/'data/reconstruction/mapillary-route-490.json'));k=json.load(open(a.ground))['planeYXZ'];j=json.load(open(a.align));s,deg,dx,dz=j['best']['parameters'];anchor=np.array(j['anchorM']);v=np.deg2rad(deg);T=np.array([[np.cos(v),-np.sin(v)],[np.sin(v),np.cos(v)]]);shift=np.array([dx,dz]);g=r['ground'];# fixed local ground band in target region
k2=np.array(g['planeBands'][-2]['planeYXZ'])
lamps=[]
for f in ['mapillary-route-lamps.json','mapillary-far-south-lamps.json','mapillary-next-south-lamps.json','mapillary-next-north-lamps.json','mapillary-490-south-lamps.json']:
 for q in json.load(open(a.repo/'data/reconstruction'/f))['fixtures']:
  P=q['centerWorldM']
  if 80<P[2]<160 and not any(np.linalg.norm(np.array(P)-v)<2 for v in lamps):lamps.append(P)
lamps=np.asarray(lamps);xz=lamps[:,[0,2]];xzs=(xz-anchor-shift)@T/s+anchor;ys=(lamps[:,1]-(xz@k2[:2]+k2[2]))/s+xzs@np.array(k[:2])+k[2];P=np.c_[xzs[:,0],ys,xzs[:,1]]
rows=[v for v in m['views'] if v['provenance']=='public'];report=[]
for r0 in rows:
 C=np.array(r0['cameraWorldM']);R=Rotation.from_quat(np.asarray(r0['quatWXYZ'])[[1,2,3,0]]).as_matrix();K=np.asarray(r0['K']);q=(P-C)@R.T;uv=np.c_[q[:,0]/np.maximum(q[:,2],.001)*K[0,0]+K[0,2],q[:,1]/np.maximum(q[:,2],.001)*K[1,1]+K[1,2]]
 im=Image.open(a.dataset/r0['role']/'images'/r0['name']).convert('RGB');d=ImageDraw.Draw(im);w,h=im.size
 vis=(q[:,2]>1)&(uv[:,0]>10)&(uv[:,0]<w-10)&(uv[:,1]>10)&(uv[:,1]<h-10)
 obs=[]
 for i in np.flatnonzero(vis):
  u,v=uv[i];d.ellipse((u-9,v-9,u+9,v+9),outline='#ff3030',width=3);d.text((u+12,v),'L'+str(i),fill='#ff3030',stroke_width=1,stroke_fill='black');obs.append({'lamp':int(i),'pixel':uv[i].tolist(),'world':lamps[i].tolist()})
 if obs:
  d.rectangle((0,0,300,30),fill='black');d.text((5,5),r0['role']+' '+r0['photoId'],fill='white');im.thumbnail((768,576));im.save(a.out/(r0['photoId']+'.jpg'),quality=89)
 report.append({'photoId':r0['photoId'],'role':r0['role'],'projections':obs})
(a.out/'report.json').write_text(json.dumps({'scale':s,'sourcePlane':k,'targetPlane':k2.tolist(),'views':report,'limits':'Provisional affine height transfer, not accepted registration. Red circles are predicted measured dusk fixtures, not manual observations.'},indent=2))
