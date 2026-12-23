"""Sparse spherical feature triangulation from three 2026 Mapillary
panoramas, using independently calibrated rotations and GPS centers.
Reject dynamic foreground, low-angle, inconsistent matches. No learned
or invented depth, and no claim of surveyed camera height.
"""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from scipy.spatial import cKDTree
p=argparse.ArgumentParser();p.add_argument('frames',type=Path);p.add_argument('report',type=Path);p.add_argument('--plot',type=Path);a=p.parse_args()
cv2.setNumThreads(2)
d=json.loads(Path('data/reconstruction/mapillary-2026-prom-upload.json').read_text());views=[]
sift=cv2.SIFT_create(nfeatures=6000,contrastThreshold=.008)
for c in d['captures'][-3:]:
 im=cv2.imread(str(a.frames/f"{c['id']}.jpg"));h,w=im.shape[:2]
 # Static architecture above ground/crowd. Exclude sky and water.
 mask=np.zeros((h,w),np.uint8);mask[int(.28*h):int(.57*h),int(.52*w):w]=255
 k,desc=sift.detectAndCompute(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),mask);q=np.array([x.pt for x in k]);az=q[:,0]/w*2*np.pi;el=(.5-q[:,1]/h)*np.pi
 rays=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],axis=-1)@np.array(c['rotationCameraToWorld']).T
 views.append({'id':c['id'],'C':np.array(c['cameraLocalM']),'rays':rays,'points':q,'desc':desc,'image':im})
def triangulate(obs):
 A=np.zeros((3,3));b=np.zeros(3)
 for i,k in obs:
  C=views[i]['C'];r=views[i]['rays'][k];M=np.eye(3)-np.outer(r,r);A+=M;b+=M@C
 if np.linalg.cond(A)>1e5:return None
 xyz=np.linalg.solve(A,b);angles=[];ds=[]
 for i,k in obs:
  ray=views[i]['rays'][k];v=xyz-views[i]['C'];ds.append(float(v@ray));angles.append(float(np.degrees(np.arccos(np.clip(v@ray/np.linalg.norm(v),-1,1)))))
 return xyz,np.array(angles),np.array(ds)
bf=cv2.BFMatcher();edges={};pairs=[]
for i,j in [(0,1),(1,2),(0,2)]:
 v,w=views[i],views[j];fwd={m.queryIdx:m.trainIdx for m,n in bf.knnMatch(v['desc'],w['desc'],k=2) if m.distance<.77*n.distance};rev={m.queryIdx:m.trainIdx for m,n in bf.knnMatch(w['desc'],v['desc'],k=2) if m.distance<.77*n.distance}
 good=[]
 for k,l in fwd.items():
  if rev.get(l)!=k:continue
  t=triangulate([(i,k),(j,l)])
  if t is None:continue
  X,e,dep=t
  if max(e)<.65 and min(dep)>2 and max(dep)<350 and -175<X[0]<5 and -100<X[2]<270 and -1<X[1]<115:good.append((k,l,X,e));edges[i,j,k]=l
 pairs.append({'captureIndices':[i,j],'reciprocalDescriptorMatches':sum(rev.get(l)==k for k,l in fwd.items()),'geometryAccepted':len(good),'medianAngularErrorDeg':float(np.median([max(q[3]) for q in good])) if good else None})
tracks=[]
for (i,j,k),l in edges.items():
 if (i,j)!=(0,1):continue
 n=edges.get((1,2,l));n2=edges.get((0,2,k))
 if n is None or n2!=n:continue
 obs=[(0,k),(1,l),(2,n)];t=triangulate(obs)
 if t is None:continue
 X,e,dep=t
 if max(e)<.65 and min(dep)>0:tracks.append({'xyz':X.tolist(),'angularErrorDeg':e.tolist(),'observations':[{'capture':views[i]['id'],'pixel':views[i]['points'][k].tolist()} for i,k in obs]})
report={'source':'andreymaznyak / Mapillary, 2026-11-20, CC BY-SA 4.0','cameraAssumptions':d['calibrationLimits'],'pairs':pairs,'threeViewTracks':tracks,'count':len(tracks),'medianMaxAngularErrorDeg':float(np.median([max(t['angularErrorDeg']) for t in tracks])) if tracks else None}
a.report.write_text(json.dumps(report,indent=2)+'\n');print(pairs,'three-view',len(tracks),'median angular',report['medianMaxAngularErrorDeg'])
if a.plot:
 from PIL import Image,ImageDraw
 out=Image.new('RGB',(1200,780),'#111111')
 for j,w in enumerate(views):
  im=Image.fromarray(cv2.cvtColor(w['image'],cv2.COLOR_BGR2RGB));q=im.crop((1024,280,2048,590)).resize((790,239));dd=ImageDraw.Draw(q)
  for t in tracks:
   uv=t['observations'][j]['pixel'];x=(uv[0]-1024)*790/1024;y=(uv[1]-280)*239/310;dd.ellipse((x-3,y-3,x+3,y+3),fill='lime')
  dd.text((10,10),w['id']+' · static three-view tracks',fill='white');out.paste(q,(10,j*255+10))
 # Plan view of sparse points and GPS cameras.
 D=ImageDraw.Draw(out);pts=np.array([t['xyz'] for t in tracks]) if tracks else np.zeros((0,3))
 x0,z0=-160,-100;s=1.1;project=lambda x,z:(815+(x-x0)*s,90+(z-z0)*s)
 for x,y,z in pts:D.ellipse((project(x,z)[0]-2,project(x,z)[1]-2,project(x,z)[0]+2,project(x,z)[1]+2),fill='#4cffa7')
 for w in views:
  x,_,z=w['C'];a1,b1=project(x,z);D.ellipse((a1-4,b1-4,a1+4,b1+4),fill='orange');D.text((a1+8,b1-3),w['id'][-4:],fill='orange')
 D.text((815,20),f'{len(tracks)} three-view tracks',fill='white');D.text((815,40),'Map-relative x/z · orange = GPS centers',fill='white')
 out.save(a.plot,quality=92)
