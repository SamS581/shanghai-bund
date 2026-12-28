"""Candidate static warm luminous points triangulated from three separated
calibrated dusk photographs. Output is a diagnostic, never automatic light
placement: manually confirm a real fixture rather than a window/traffic."""
import cv2,numpy as np,json,itertools
from pathlib import Path
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];rows=(54,55,56);ims=[];cands=[]
for i in rows:
 im=cv2.resize(cv2.imread(str(R/f'northern-lawn-landward-training{i}-private.jpg')),(1500,1125));ims.append(im);hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV);b,g,r=cv2.split(im);yy,xx=np.indices(r.shape)
 m=(hsv[:,:,0]>=3)&(hsv[:,:,0]<=35)&(hsv[:,:,1]>40)&(hsv[:,:,2]>190)&(r.astype('int16')-b.astype('int16')>40)&(yy>150)&(yy<570)
 n,L,st,cen=cv2.connectedComponentsWithStats(m.astype(np.uint8),8);pts=[]
 for j in range(1,n):
  x,y,w,h,area=st[j]
  if area<3 or area>350 or max(w,h)>34 or max(w,h)/max(min(w,h),1)>6:continue
  ys,xs=np.where(L==j);v=hsv[ys,xs,2].astype(float)+1;xy=np.array([np.average(xs,weights=v),np.average(ys,weights=v)])
  pts.append(xy)
 cands.append(np.array(pts))
 print('source blobs',i,len(pts))
def ray(x):
 d=(np.r_[x,1.]@np.linalg.inv(K).T)@A;return d/np.linalg.norm(d)
D=[np.array([ray(x)for x in p])for p in cands]
def solve(ix):
 S=np.zeros((3,3));b=np.zeros(3)
 for j,k in enumerate(ix):
  d=D[j][k];M=np.eye(3)-np.outer(d,d);S+=M;b+=M@C[rows[j]]
 if np.linalg.cond(S)>1e7:return None
 return np.linalg.solve(S,b)
def proj(p,j):
 q=(p-C[rows[j]])@A.T
 if q[2]<=0:return np.array([-1e9,-1e9])
 return q[:2]/q[2]*K[0,0]+K[:2,2]
out=[]
for a,b in itertools.product(range(len(cands[0])),range(len(cands[1]))):
 d,e=D[0][a],D[1][b]
 if np.linalg.norm(np.cross(d,e))<.025:continue
 mat=np.column_stack((d,-e));t=np.linalg.lstsq(mat,C[rows[1]]-C[rows[0]],rcond=None)[0]
 if not np.all((t>4)&(t<90)):continue
 p=(C[rows[0]]+d*t[0]+C[rows[1]]+e*t[1])/2
 if np.linalg.norm(C[rows[0]]+d*t[0]-(C[rows[1]]+e*t[1]))>.35:continue
 if not -4.0<p[1]<7.5:continue
 q=proj(p,2);dist=np.linalg.norm(cands[2]-q,axis=1);c=int(np.argmin(dist))
 if dist[c]>9:continue
 p=solve((a,b,c))
 if p is None:continue
 err=[float(np.linalg.norm(proj(p,j)-cands[j][k]))for j,k in enumerate((a,b,c))]
 if np.median(err)>3.5 or max(err)>7 or not -4.0<p[1]<7.5:continue
 out.append({'point':p.tolist(),'indices':[a,b,c],'pixels':[cands[j][k].tolist()for j,k in enumerate((a,b,c))],'medianPixelError':float(np.median(err)),'maxPixelError':max(err)})
out.sort(key=lambda x:x['medianPixelError']);unique=[]
for x in out:
 if any(np.linalg.norm(np.array(x['point'])-y['point'])<.35 for y in unique):continue
 unique.append(x)
for k,x in enumerate(unique[:45]):
 x['candidate']=k
 for j in range(3):
  u,v=np.rint(x['pixels'][j]).astype(int);cv2.circle(ims[j],(u,v),9,(0,255,0),2);cv2.putText(ims[j],str(k),(u+9,v-7),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0),2)
for j,i in enumerate(rows):cv2.imwrite(str(R/f'northern-dusk-lamp-candidates-{i}-private.jpg'),ims[j])
(R/'northern-dusk-lamp-tracks-private.json').write_text(json.dumps(unique,indent=2));rep={'trainingViews':3,'candidateTriangulatedWarmPoints':len(unique),'limits':'Candidate luminous blobs may be windows, moving traffic, or reflections; not selected fixtures. Manual genuine fixture confirmation and actual ground/height support required.'};print(rep);(R/'northern-dusk-lamp-tracks-public.json').write_text(json.dumps(rep,indent=2))
