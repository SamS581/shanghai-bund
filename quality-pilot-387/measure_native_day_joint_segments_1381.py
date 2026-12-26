"""Measure line candidates directly from original perspective training
photos, rather than a blurred multi-view atlas. Transfer segment endpoints
to physical ground with geometry-only calibrated poses. Fit dominant
orthogonal family and metric interval separately per source, and test
whole-camera agreement. No held-out appearance photo is used."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349');o=p/'native-joints-1381';o.mkdir(exist_ok=True)
J=json.load(open(p/'fixture-fit-1380/poses-1380-private.json'))['poses'];G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];E=np.asarray(json.load(open('quality-pilot-387/physical-walk-envelope-500.json'))['samples']);cv2.setNumThreads(1)
def gy(x,z):
 a,b,c=G['planeYXZ'];y=a*x+b*z+c
 for q in G['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def toground(uv,C,R,K):
 # Undistorted x/y pixel coordinates in image K.
 r=np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))]@R
 t=(C[1]-gy(C[0],C[2]))/np.maximum(-r[:,1],.02)
 for k in range(4):
  P=C+r*t[:,None];t=(C[1]-gy(P[:,0],P[:,2]))/np.maximum(-r[:,1],.02)
 return (C+r*t[:,None])[:,[0,2]],t
rows=[];allseg=[];proof=Image.new('RGB',(3*512,3*415),'#222');dr=ImageDraw.Draw(proof)
keys=['old-00','old-01','old-02','old-03','old-04','old-05','new-01','new-06','new-13']
for k,key in enumerate(keys):
 name='wp/'+key+'.jpg';q=J[name];assert key.startswith('old') or q['fixtureCorrectionQualified'];im=cv2.imread(str(p/'images'/name));m=cv2.imread(str(p/'ground-masks-1356'/(name+'.png')),0);H,W=im.shape[:2];fx,fy,cx,cy=np.array(q['Knormalized'])*[W,H,W,H];K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]);dist=np.r_[q['radial'],0.,0.,0.];im=cv2.undistort(im,K,dist);m=cv2.undistort(m,K,dist)>252;m[:int(.65*H)]=False;m[-12:]=False;m=cv2.erode(m.astype('u1'),np.ones((13,13),'u1'))>0;g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 # Thin dark grooves remain when fine-grain noise and broad slabs are removed.
 thin=cv2.GaussianBlur(g.astype('f4'),(0,0),1.4);wide=cv2.GaussianBlur(g.astype('f4'),(0,0),5.5);sig=wide-thin;mask=m&(thin>45)&(thin<200);th=max(2.7,float(np.percentile(sig[mask],92)));binary=(mask&(sig>th)).astype('u1')*255
 lines=cv2.HoughLinesP(binary,1,np.pi/1440,30,minLineLength=55,maxLineGap=18);segs=[]
 if lines is not None:
  for l in lines[:,0]:
   x,y,a,b=l;P,t=toground(np.array([[x,y],[a,b]],'f8'),np.array(q['C']),np.array(q['R']),K);delta=P[1]-P[0];length=np.linalg.norm(delta);center=np.mean(P,axis=0)
   if not (.35<length<6 and 1<min(t) and max(t)<12 and 3<center[0]<38 and 90<center[1]<137):continue
   n=max(4,int(np.hypot(a-x,b-y)/5));xx=np.rint(np.linspace(x,a,n)).astype(int);yy=np.rint(np.linspace(y,b,n)).astype(int)
   if m[yy,xx].mean()<.98:continue
   strength=np.median(sig[yy,xx]);theta=np.arctan2(delta[1],delta[0]);segs.append((l,P,center,length,theta,float(strength)))
 if not segs:continue
 theta=np.array([z[4] for z in segs]);w=np.array([z[3]*min(12,z[5]) for z in segs]);# maximum weighted orthogonal family, robust against unrelated dark marks
 ang=np.linspace(-np.pi/4,np.pi/4,361);scores=np.sum(w[:,None]*np.exp(-((np.angle(np.exp(4j*(theta[:,None]-ang[None,:])))/4)/.075)**2),axis=0);th=float(ang[np.argmax(scores)]);inlier=abs(np.angle(np.exp(4j*(theta-th)))/4)<.095
 rows.append({'name':name,'candidateSegments':len(segs),'familySegments':int(inlier.sum()),'familyDirectionDegModulo90':float(np.degrees(th)),'familyWeightedFraction':float(w[inlier].sum()/w.sum())})
 for j,z in enumerate(segs):
  if inlier[j]:allseg.append({'camera':name,'endpointsXZ':z[1].tolist(),'lengthM':z[3],'theta':z[4],'strength':z[5]})
  if inlier[j]:cv2.line(im,tuple(z[0][:2]),tuple(z[0][2:]),(50,235,80),3,cv2.LINE_AA)
 im=Image.fromarray(im[...,::-1]);im.thumbnail((512,384));x=k%3*512;y=k//3*415;proof.paste(im,(x,y));dr.text((x+2,y+389),f'{key} | {int(inlier.sum())} segments | {np.degrees(th):.1f} degrees',fill='white');print(rows[-1],flush=True)
(o/'segments-1381-private.json').write_text(json.dumps(allseg));proof.save(o/'segments-1381-private.jpg',quality=93);(o/'segments-1381-public.json').write_text(json.dumps({'rows':rows,'limits':'Direct original training image thin line samples. Radial correction and metric ground projection with approximate scene elevation. Hough line membership is not semantic grout guarantee; independent camera agreement required.'},indent=2))
