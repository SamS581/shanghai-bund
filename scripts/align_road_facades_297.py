"""Test road/promenade cross-source registration via rectified facade atlas.
The existing geographically fitted planes are only a diagnostic reference.
Matches are held-out by complete road image. No rendering selection here.
"""
import argparse,json,zlib
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('scene',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True);cv2.setNumThreads(2)
def ecef(lon,lat,h=0):
 lon,lat=np.radians([lon,lat]);N=6378137./np.sqrt(1-.00669437999014*np.sin(lat)**2);return np.array([(N+h)*np.cos(lat)*np.cos(lon),(N+h)*np.cos(lat)*np.sin(lon),(N*(1-.00669437999014)+h)*np.sin(lat)])
def enu(lon,lat):
 lon,lat=np.radians([lon,lat]);s,c=np.sin(lon),np.cos(lon);t,u=np.sin(lat),np.cos(lat);return np.array([[-s,c,0],[-t*c,-t*s,u],[u*c,u*s,t]])
E=enu(121.48613,31.2397);O=ecef(121.48613,31.2397);cl=json.loads(zlib.decompress((a.root/'road.cluster').read_bytes()))[0];ref=cl['reference_lla'];off=E@(ecef(ref['longitude'],ref['latitude'],ref['altitude'])-O);frame=E@enu(ref['longitude'],ref['latitude']).T
rows=sorted([json.loads(f.read_text()) for f in a.root.glob('[0-9]*.json')],key=lambda q:q['captured_at']);shots=list(cl['shots'].values());poses=[];T=np.array([[1,0,0],[0,0,-1],[0,1,0.]])
for i,r in enumerate(rows):
 q=min(shots,key=lambda q:abs(q['capture_time']-r['captured_at']/1000));assert abs(q['capture_time']-r['captured_at']/1000)<.12
 R=Rotation.from_rotvec(q['rotation']).as_matrix();C=frame@(-R.T@np.array(q['translation']))+off;Rw=R@frame.T;poses.append((C@T,Rw@T))
# world x/east,y/up,z/south: ENU row @ T
m=json.load(open(a.scene/'scene-manifest.json'));lookup={r['id']:r for r in m['historicTimeFacades']['rows']};sift=cv2.SIFT_create(nfeatures=3000,contrastThreshold=.008);bf=cv2.BFMatcher();records=[]
for g in m['historicConsensus']['rows']:
 r=lookup[g['id']];im=np.array(Image.open(a.scene/g['texture']).convert('RGBA'));H,W=im.shape[:2];c=np.array(r['frontXZ']);t=np.array(r['tangentXZ']);n=np.array(r['eastNormalXZ']);u=((np.arange(W)+.5)/W-.5)*r['widthM'];y=r['baseY']+(H-np.arange(H)-.5)/H*r['modeledFacadeHeightM'];U,Y=np.meshgrid(u,y);P=np.stack([c[0]+U*t[0],Y,c[1]+U*t[1]],-1);base=cv2.cvtColor(im[:,:,:3],cv2.COLOR_RGB2GRAY);mask=cv2.erode(np.uint8(im[:,:,3]>128)*255,np.ones((5,5),np.uint8));kp,des=sift.detectAndCompute(base,mask)
 if des is None:continue
 uv0=np.array([q.pt for q in kp]);rr=[];cand=[]
 for i,(C,R) in enumerate(poses):
  v=P-C;pc=v@R.T;z=pc[...,2];f,k1,k2=rows[i]['camera_parameters'];f=f*2016;un=pc[...,0]/np.maximum(z,.01);vn=pc[...,1]/np.maximum(z,.01);rad=1+k1*(un**2+vn**2)+k2*(un**2+vn**2)**2;px=un*rad*f+1007.5;py=vn*rad*f+755.5
  ok=(z>3)&(px>1000)&(px<2010)&(py>20)&(py<680)&(mask>0);score=int(ok.sum())
  if score>1200:cand.append((score,i,px.astype('f4'),py.astype('f4'),ok))
 cand.sort(reverse=True,key=lambda a:a[0]);chosen=[];train=[q for q in cand if q[1]%5!=4][:10];hold=[q for q in cand if q[1]%5==4][:4]
 for score,i,px,py,ok in train+hold:
  photo=cv2.imread(str(a.root/(rows[i]['id']+'.jpg')),cv2.IMREAD_REDUCED_COLOR_2);view=cv2.remap(photo,px,py,cv2.INTER_LINEAR);gray=cv2.cvtColor(view,cv2.COLOR_BGR2GRAY);k,d=sift.detectAndCompute(gray,cv2.erode(np.uint8(ok)*255,np.ones((5,5),np.uint8)))
  if d is None or len(d)<10:continue
  uv1=np.array([q.pt for q in k]);match={v.queryIdx:v.trainIdx for v,n in bf.knnMatch(des,d,k=2) if v.distance<.75*n.distance};rev={v.queryIdx:v.trainIdx for v,n in bf.knnMatch(d,des,k=2) if v.distance<.75*n.distance};pairs=[(v,w) for v,w in match.items() if rev.get(w)==v]
  if len(pairs)<6:continue
  a0,b0=np.array(pairs).T;src=uv1[b0];dst=uv0[a0];M,inlier=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=3,maxIters=3000)
  if M is None:continue
  inlier=inlier.ravel().astype(bool);scale=np.linalg.norm(M[0,:2]);center=np.array([W/2,H/2]);shift=M[:,:2]@center+M[:,2]-center
  if np.sum(inlier)<6 or scale<.80 or scale>1.20 or np.linalg.norm(shift)>100:continue
  err=np.linalg.norm(src@M[:,:2].T+M[:,2]-dst,axis=1);rec={'id':rows[i]['id'],'role':'holdout' if i%5==4 else 'train','inliers':int(inlier.sum()),'totalReciprocal':len(pairs),'medianErrorPixels':float(np.median(err[inlier])),'shiftAtlasPixels':shift.tolist(),'scale':float(scale),'matrix':M.tolist()};rr.append(rec)
  if len(chosen)<2 and rec['role']=='train':
   comparison=np.hstack([im[:,:,:3],cv2.cvtColor(view,cv2.COLOR_BGR2RGB)]);comparison[:,W:][~ok]=35
   Image.fromarray(comparison).save(a.out/(g['id']+'-'+rows[i]['id']+'.jpg'),quality=92);chosen.append(i)
 records.append({'facade':g['id'],'name':r['name'],'candidateRoadViews':len(cand),'matches':rr});print(r['name'],len(cand),[(q['role'],q['inliers'],q['shiftAtlasPixels']) for q in rr],flush=True)
(a.out/'report.json').write_text(json.dumps({'method':'Independent road rectification vs selected dusk atlas, unconstrained similarity diagnostic not calibration','rows':records,'limits':'Uses fitted facade planes, with missing depth and source occlusion. Held-out roads never used to fit a global transform; similarity fits are diagnostic only and not evidence of independent image prediction.'},indent=2))
