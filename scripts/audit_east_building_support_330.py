"""Collect actual cross-supported far stereo samples; assess support for
mapped Pudong building candidates. Map footprints are priors only; no
invented surface samples and no holdout imagery."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
import cv2
cv2.setNumThreads(1);poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'];out=Path('east-building-support-330');out.mkdir(exist_ok=True);points=[];view=[];support=[]
for j,q in enumerate(poses):
 id=q['id'];C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld']);d=np.load('capture/depth/'+id+'.npz');H,W=d['shape'];ix=d['index'];depth=d['depth'];az=(ix%W+.5)/W*2*np.pi;el=(.5-(ix//W+.5)/H)*np.pi;v=np.stack([np.sin(az)*np.cos(el),np.sin(el),-np.cos(az)*np.cos(el)],-1)@Q.T;P=C+v*depth[:,None];lab=np.asarray(Image.open('capture/train/'+id+'-labels.png').resize((W,H),Image.Resampling.NEAREST)).ravel()[ix]
 ok=(depth>300)&(depth<2400)&(d['agree']>=2)&(P[:,0]>250)&(P[:,1]>-10)&(P[:,1]<700)&(v[:,0]>.3)&np.isin(lab,[2,3])
 points.append(P[ok]);view.append(np.full(ok.sum(),j,'i2'));support.append(d['agree'][ok])
P=np.concatenate(points);V=np.concatenate(view);S=np.concatenate(support);np.savez_compressed(out/'far-stereo-points.npz',points=P.astype('f4'),trainingOrdinal=V,agreement=S)
b=json.load(open('bund-progress/data/bund-osm.json'))['east'];rows=[]
# Plane-neighborhood query to assess measured samples within 30m of a
# footprint boundary and approximate roof bounds; overlap is diagnostic,
# not exclusive structure assignment.
for q in b:
 name=q.get('name','');h=float(q['height']);ring=np.asarray(q['ring'],dtype=np.float32)
 if not name or h<20 or len(ring)<3:continue
 lo=ring.min(0)-30;hi=ring.max(0)+30;ok=(P[:,0]>=lo[0])&(P[:,0]<=hi[0])&(P[:,2]>=lo[1])&(P[:,2]<=hi[1])&(P[:,1]<=h+40)
 ix=np.flatnonzero(ok);XZ=P[ix][:,[0,2]];ds=np.full(len(ix),1e9)
 for a,c in zip(ring,np.roll(ring,-1,axis=0)):
  u=c-a;qv=(XZ-a)@u/max(np.dot(u,u),.001);pr=a+np.clip(qv,0,1)[:,None]*u;ds=np.minimum(ds,np.linalg.norm(XZ-pr,axis=1))
 ix=ix[ds<30];pts=P[ix]
 if len(ix):
  bins=np.floor(pts[:,1]/10).astype(int);coverage=len(np.unique(bins));rr={'name':name,'mapHeightM':h,'mapCenterXZ':ring.mean(0).tolist(),'supportedDepthSamples':len(ix),'distinctTrainViews':len(np.unique(V[ix])),'medianHeightM':float(np.median(pts[:,1])),'p90HeightM':float(np.quantile(pts[:,1],.9)),'10mVerticalBands':coverage,'high70PercentSamples':int((pts[:,1]>.7*h).sum())}
 else:rr={'name':name,'mapHeightM':h,'mapCenterXZ':ring.mean(0).tolist(),'supportedDepthSamples':0,'distinctTrainViews':0}
 rows.append(rr)
rows.sort(key=lambda r:r['supportedDepthSamples'],reverse=True);report={'distinctTrainViews':len(poses),'farBuildingStereoSamples':len(P),'measuredDepthRangeM':[float(P[:,0].min()),float(P[:,0].max())] if len(P) else [],'buildings':rows,'limits':'Samples within 30m mapped footprint boundary and height+40m; neighborhoods overlap and association is uncertain. No claim of measured building shape until plane fit and independent source evaluation.'};(out/'report.json').write_text(json.dumps(report,indent=2));print('samples',len(P),flush=True)
for r in rows[:24]:print(r,flush=True)
# Orthographic map diagnostic with actual depth samples, named building locations.
W,H=1080,720;img=Image.new('RGB',(W,H),'#152433');D=ImageDraw.Draw(img);xmin,xmax=250,2100;zmin,zmax=-800,1000
def xy(x,z):return (40+(x-xmin)/(xmax-xmin)*(W-80),40+(z-zmin)/(zmax-zmin)*(H-80))
for q in b:
 ring=np.array(q['ring']);D.polygon([xy(x,z) for x,z in ring],outline='#3f596a')
for x,y,z in P[::max(1,len(P)//200000)]:
 if xmin<x<xmax and zmin<z<zmax:D.point(xy(x,z),fill=tuple(int(v) for v in [50+min(y/3,180),190,100+min(y/5,120)]))
for r in rows[:17]:
 x,z=r['mapCenterXZ'];u,v=xy(x,z);D.ellipse((u-3,v-3,u+3,v+3),fill='white');D.text((u+4,v+3),r['name'][:23],fill='white')
D.text((10,10),'Cross-supported actual far stereo samples, projected on map footprints (uncertain assignment)',fill='white');img.save(out/'far-support-map.jpg',quality=94)
