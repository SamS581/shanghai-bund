"""Fit a bevelled vertical shaft outline using measured wall normals and training sky silhouettes."""
from pathlib import Path
from scipy.optimize import least_squares
from scipy.ndimage import binary_opening,binary_closing
from PIL import Image,ImageDraw
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-guangming-1768';O=J/'signal-guangming-shaft-1778';a=json.load(open(O/'shaft-tracks-public.json'));c={x['row']:x for x in json.load(open(D/'guangming-context-public.json'))['views']};c.update({x['row']:x for x in json.load(open(O/'shaft-training-extra-public.json'))['views']});train=a['trainRows'];reserve=[62,69,70]
Q=np.asarray([q['worldXYZ']for q in a['records'] if q['baselineM']>=12])
# Constrain east-wall orientation to the geographically and visually supported direction.
R=Q[(Q[:,0]>181)&(Q[:,2]>615)&(Q[:,2]<641)][:,[0,2]];best=None
for t in np.linspace(.12,.30,181):
 n=np.array([np.cos(t),np.sin(t)]);v=R@n
 for off in np.quantile(v,np.linspace(.1,.9,40)):
  d=np.abs(v-off);m=d<.6
  if m.sum()<10:continue
  score=m.sum()*min(1,(np.percentile(R[m,1],90)-np.percentile(R[m,1],10))/17)
  if best is None or score>best[0]:best=(score,n,off,m.sum(),float(np.median(d[m])))
_,n2,c2,k2,r2=best
p=json.load(open(O/'shaft-planes-public.json'))['planes'][1];n1=np.asarray(p['normalXZ']);c1=p['offset']
def path(i):
 p=D/f'source{i}-guangming-private.jpg';return p if p.exists()else O/p.name
# The sky threshold is fixed for all images before fitting. Horizontal bands are above nearby obstruction.
def edges(i):
 a=np.asarray(Image.open(path(i)),float)/255;sky=(a[:,:,2]-a[:,:,0]>.08)&(a[:,:,2]-a[:,:,1]>.025)&(a[:,:,0]>.35)&(a[:,:,2]>.55)
 out=[]
 for y in [310,350,390,430]:
  s=sky[y-3:y+4].mean(0)>.7;non=binary_opening(~s,np.ones(5));non=binary_closing(non,np.ones(15));k=np.flatnonzero(non[400:700])+400
  if len(k):out.append([y,int(k[0]),int(k[-1])])
 return np.asarray(out)
obs={i:edges(i)for i in train+reserve}
def project(i,P):
 q=c[i];cc=np.array(q['C']);f=np.array(q['target'])-cc;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=np.asarray(P)-cc;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1)
def edges_pred(i,P,ys):
 a=project(i,np.column_stack([P[:,0],np.full(len(P),25.),P[:,1]]));b=project(i,np.column_stack([P[:,0],np.full(len(P),100.4),P[:,1]]));v=b-a;x=a[None,:,0]+(ys[:,None]-a[None,:,1])*v[None,:,0]/v[None,:,1];return np.column_stack([x.min(1),x.max(1)])
# Six-sided shaft: two exposed planes and measured narrow corner chamfer; rear footprint remains approximate.
P0=np.array([[155,638],[159.6,617.5],[179.3,611.3],[188.1,613.5],[183.1,638.5],[169.0,645.]])
def obj(x):
 P=x.reshape(-1,2);e=np.concatenate([(edges_pred(i,P,obs[i][:,0])-obs[i][:,1:]).ravel()for i in train]);prior=np.r_[(P[[1,2]]@n1-c1)*6,(P[[3,4]]@n2-c2)*6,((P-P0)*.65).ravel()];return np.r_[e,prior]
sol=least_squares(obj,P0.ravel(),bounds=((P0-4).ravel(),(P0+4).ravel()),loss='soft_l1',f_scale=2,max_nfev=1000).x.reshape(-1,2)
old=np.array([[159.896255,616.71313],[188.480743,615.01428],[191.53360,641.841125],[162.94911,643.53998]])
out={'limits':'Photo shaft silhouette constrained by 12 training views and two robust observed wall planes. Rear and narrow chamfer remain approximate. The 3 local wholly held-out camera images are used for evaluation only, not fit. No roof or podium modification selected.','footprintXZ':sol.tolist(),'oldFootprintXZ':old.tolist(),'shaftYRange':[25,100.4],'eastPlane':{'normalXZ':n2.tolist(),'offset':float(c2),'inliers':int(k2),'medianResidualM':r2},'southPlane':p,'rows':[]}
for i in train+reserve:
 prev=edges_pred(i,old,obs[i][:,0]);pred=edges_pred(i,sol,obs[i][:,0]);e0=np.abs(prev-obs[i][:,1:]);e=np.abs(pred-obs[i][:,1:]);out['rows'].append({'row':i,'role':'train'if i in train else'reserve','observedYLR':obs[i].tolist(),'previousMedianPx':float(np.median(e0)),'newMedianPx':float(np.median(e)),'previousMaxPx':float(np.max(e0)),'newMaxPx':float(np.max(e))})
 im=Image.open(path(i));dr=ImageDraw.Draw(im)
 for P,co in [(old,'#e04c4c'),(sol,'#38ef7e')]:
  A=project(i,np.column_stack([P[:,0],np.full(len(P),25.),P[:,1]]));B=project(i,np.column_stack([P[:,0],np.full(len(P),100.4),P[:,1]]))
  for x,y in zip(A,B):dr.line([tuple(x),tuple(y)],fill=co,width=2)
  dr.line([tuple(z)for z in np.vstack([A,A[:1]])],fill=co,width=2);dr.line([tuple(z)for z in np.vstack([B,B[:1]])],fill=co,width=2)
 im.crop((350,130,760,800)).save(O/f'outline-{i}-private.jpg',quality=94)
(O/'shaft-outline-public.json').write_text(json.dumps(out,indent=2));print('footprint',sol)
for r in out['rows']:print(r['row'],r['role'],round(r['previousMedianPx'],2),'->',round(r['newMedianPx'],2))
