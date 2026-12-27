"""Source training-only rectified paving study. Infer likely joint direction,
spacing and color statistics; broad diagnostic plane depth, not survey geometry."""
import cv2,numpy as np,json
from pathlib import Path
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];G=np.load(O/'lower-plaza-coarse-sweep-private.npz');rows=[62,63,65,67,68];res=.020
lo=[float(G['gridX'].min()),float(G['gridZ'].min())];hi=[float(G['gridX'].max()),float(G['gridZ'].max())]
x,z=np.meshgrid(np.arange(lo[0],hi[0]+.001,res),np.arange(lo[1],hi[1]+.001,res));p=np.c_[x.ravel(),np.full(x.size,float(G['height'])),z.ravel()];report=[];hist=np.zeros(180);images=[]
for i in rows:
 im=cv2.imread(str(O/f'lower-plaza-training{i}-native-private.jpg'));mask=cv2.imread(str(O/f'lower-plaza-training{i}-mask-private.png'),0);q=(p-C[i])@A.T;t=q@K.T;uv=t[:,:2]/t[:,2:3];u=uv[:,0].astype(np.float32).reshape(x.shape);v=uv[:,1].astype(np.float32).reshape(x.shape)
 c=cv2.remap(im,u,v,cv2.INTER_LINEAR);ok=(cv2.remap(mask,u,v,cv2.INTER_NEAREST)>0)&(q[:,2].reshape(x.shape)>0);sat=c.max(2)-c.min(2);ok &= (sat<55)&(c.mean(2)>40)&(c.mean(2)<220)
 # Source color appearance only. Exclude masked borders for line fitting.
 interior=cv2.erode(ok.astype(np.uint8),np.ones((7,7),np.uint8))>0;gray=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY);e=cv2.Canny(gray,23,65);e[~interior]=0
 lines=cv2.HoughLinesP(e,1,np.pi/180,threshold=22,minLineLength=14,maxLineGap=5);a=[]
 if lines is not None:
  for l in lines.reshape(-1,4):
   dx,dy=l[2]-l[0],l[3]-l[1];length=np.hypot(dx,dy);theta=np.arctan2(dy,dx)*180/np.pi%180;hist[int(theta)%180]+=length;a.append((theta,length))
 pix=c[ok][:,::-1];percent=np.percentile(pix,[10,50,90],axis=0).tolist() if len(pix) else []
 report.append({'trainingView':i,'sourceRectifiedPixels':int(ok.sum()),'lineSegments':len(a),'encodedRGBPercentiles':percent})
 rgba=np.dstack([c,ok.astype(np.uint8)*255]);cv2.imwrite(str(O/f'lower-plaza-training{i}-rectified-private.png'),rgba);images.append(rgba)
 # retain actual source line evidence separately
 cv2.imwrite(str(O/f'lower-plaza-training{i}-edges-private.png'),e)
# robust cyclic angular histogram
sm=sum(np.roll(hist,j)for j in range(-4,5));peaks=[]
for _ in range(4):
 k=int(np.argmax(sm));peaks.append({'angleDeg':k,'lengthVotes':float(sm[k])});sm[(np.arange(k-12,k+13)%180)]=0
(O/'lower-plaza-stone-study-public.json').write_text(json.dumps({'limits':'Training source rectification on broad appearance-sweep plane; line orientation diagnostic, not independently measured joint spacing or physical reflectance.','rectifiedSampleM':res,'sourceStatistics':report,'anglePeaks':peaks},indent=2))
print(report,peaks,flush=True)
