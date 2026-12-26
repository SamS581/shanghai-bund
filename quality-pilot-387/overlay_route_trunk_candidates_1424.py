"""Native source overlay of each potential woody axis from 1423.
For each axis choose two geometry-independent training camera examples by
measured support, not visual attractiveness. One geometry-reserve camera
and one fit camera, full 7680 original resampled into a calibrated crop.
No appearance holdouts. Human/visual inspection required: many columns
may be foliage, masonry or branches rather than actual identifiable trunks.
"""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
p=Path('quality-pilot-387');s=p/'route-trunks-1423';o=s/'overlays-1424';o.mkdir(exist_ok=True);R=json.load(open(s/'trunks-1423-private.json'));D=np.load(s/'neutral-vegetation-points-1423-private.npz');P=D['points'];H=D['height'];I=D['camera'];Q=sorted([q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train'],key=lambda q:q['cameraLocalM'][2]);G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];tree=cKDTree(P[:,[0,2]]);cv2.setNumThreads(1)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
W=448;Hpx=448;f=W/(2*np.tan(np.deg2rad(37/2)));Y,X=np.mgrid[:Hpx,:W];pages=[];rows=[];cache={}
def im(q):
 id=q['id']
 if id not in cache:
  a=cv2.imread(str(Path('native-route-train')/(id+'.jpg')));assert a.shape[:2]==(3840,7680);cache[id]=a
  if len(cache)>4:cache.pop(next(iter(cache)))
 return cache[id]
for j,q in enumerate(R):
 base=np.asarray(q['baseXZ']);slope=np.asarray(q['slopeXZPerHeight']);h0,h1=q['observedHeightIntervalM'];n=np.asarray(tree.query_ball_point(base+slope*(h0+h1)*.5,.65),'i4');dist=np.linalg.norm(P[n][:,[0,2]]-(base+H[n,None]*slope),axis=1);n=n[(H[n]>=h0)&(H[n]<=h1)&(dist<q['radiusM']+.12)];cams,cnt=np.unique(I[n],return_counts=True);pair=[]
 for reserve in (True,False):
  eligible=[]
  for idx,count in zip(cams,cnt):
   if (idx%4==1)!=reserve:continue
   C=np.asarray(Q[idx]['cameraLocalM']);dist=np.linalg.norm(C[[0,2]]-base)
   if not 4<dist<28:continue
   if pair and abs(C[2]-Q[pair[0]]['cameraLocalM'][2])<2.5:continue
   eligible.append((float(count/(dist+2)**.5),int(idx),int(count)))
  if eligible:pair.append(max(eligible)[1])
 if len(pair)<2:continue
 if j%8==0 or not pages:pages.append(Image.new('RGB',(4*W,8*(Hpx+31)),'#232830'))
 page=pages[-1];y0=(j%8)*(Hpx+31);draw=ImageDraw.Draw(page);case=[]
 def axis(h):
  A=base+slope*h;return np.array([A[0],gy(base[0],base[1])+h,A[1]])
 for k,idx in enumerate(pair):
  cam=Q[idx];C=np.asarray(cam['cameraLocalM']);target=axis((h0+h1)*.5);fw=target-C;fw/=np.linalg.norm(fw);right=np.cross(fw,[0,1,0]);right/=np.linalg.norm(right);down=np.cross(fw,right);R0=np.stack([right,down,fw]);ray=np.stack([(X+.5-W/2)/f,(Y+.5-Hpx/2)/f,np.ones_like(X)],-1)@R0;ray=ray@np.asarray(cam['rotationCameraToWorld']);norm=np.linalg.norm(ray,axis=-1);u=((np.arctan2(ray[...,0],-ray[...,2])/(2*np.pi)%1)*7680-.5).astype('f4');v=((.5-np.arcsin(np.clip(ray[...,1]/norm,-1,1))/np.pi)*3840-.5).astype('f4');rgb=cv2.remap(im(cam),u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[...,::-1];A=Image.fromarray(rgb);B=A.copy();g=ImageDraw.Draw(B)
  def project(P):
   v=(P-C)@R0.T;return tuple(v[:2]/v[2]*f+[W/2,Hpx/2])
  aa,bb=project(axis(h0)),project(axis(h1));g.line([aa,bb],fill='#55ffb7',width=3);g.ellipse([aa[0]-4,aa[1]-4,aa[0]+4,aa[1]+4],outline='yellow',width=2);g.ellipse([bb[0]-4,bb[1]-4,bb[0]+4,bb[1]+4],outline='yellow',width=2)
  for sign in [-1,1]:
   dr=right*q['radiusM']*sign;g.line([project(axis(h0)+dr),project(axis(h1)+dr)],fill='#f6dd6a',width=2)
  # show actual projected supporting points from that one source, not
  # falsely suggesting every source pixel is a verified trunk.
  ids=n[I[n]==idx]
  for z in ids[::max(1,len(ids)//80)]:
   a,b=project(P[z]);g.ellipse((a-1,b-1,a+1,b+1),fill='#fd795a')
  x=2*k*W;page.paste(A,(x,y0));page.paste(B,(x+W,y0));draw.text((x+4,y0+Hpx+5),f"Axis {j+1:02d} | {'GEOM RESERVE' if idx%4==1 else 'FIT'} source + measured overlay | {len(ids)} points",fill='white');case.append({'sourceId':cam['id'],'role':'geometry-reserve' if idx%4==1 else 'fit','stationM':float(C[2]),'actualSupportPoints':len(ids),'cropCameraWorldToCamera':R0.tolist(),'cameraWorldM':C.tolist()})
 rows.append({'candidateIndex':j+1,'views':case})
 print(j+1,len(rows),flush=True)
for i,im in enumerate(pages):im.save(o/f'axes-{i+1:02d}-1424-private.jpg',quality=93)
(o/'overlays-1424-private.json').write_text(json.dumps(rows,indent=2));(o/'overlays-1424-public.json').write_text(json.dumps({'candidateAxes':len(R),'candidateAxesWithTwoIndependentSourceCrops':len(rows),'actualResampledSourceViews':2*len(rows),'limits':'Exact calibrated native crop overlays of approximate columns; not render or proof of trunk identities. Geometry reserves only from TRAIN role. Visual vetting and active scene audit required.'},indent=2));print('two-view source candidates',len(rows),flush=True)
