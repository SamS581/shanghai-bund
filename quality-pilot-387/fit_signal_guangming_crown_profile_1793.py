"""Recover a bounded multi-tier architectural crown outline from the actual multiview sky silhouette."""
from pathlib import Path
from PIL import Image,ImageDraw
from scipy.ndimage import binary_opening,binary_closing
from scipy.optimize import least_squares
import numpy as np,json
J=Path('quality-pilot-387/journey-expansion-1493');D=J/'signal-south-guangming-1768';A=J/'signal-guangming-shaft-1778';O=J/'signal-guangming-crown-profile-1793';O.mkdir(exist_ok=True)
fit=json.load(open(A/'shaft-outline-public.json'));P=np.asarray(fit['footprintXZ']);center=P.mean(0);cams={q['row']:q for q in json.load(open(D/'guangming-context-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(A/'shaft-training-extra-public.json'))['views']});train=[q['row'] for q in fit['rows'] if q['role']=='train'];reserve=[62,69,70]
ys=np.array([25.,100.4,108.,116.,124.,132.,140.,149.9]);baseSpire=np.array([171.952,629.381]);tip=np.array([172.274,164.55,629.125])
def path(i):
 p=D/f'source{i}-guangming-private.jpg';return p if p.exists() else A/p.name
def edges(i):
 a=np.asarray(Image.open(path(i)),float)/255;obs=[]
 for y in range(150,271,10):
  row=np.median(a[y-2:y+3],axis=0);L=np.median(row[330:380],axis=0);R=np.median(row[720:770],axis=0);t=np.clip((np.arange(1100)-355)/(745-355),0,1);bg=L+(R-L)*t[:,None]
  d=np.linalg.norm(row-bg,axis=1);k=binary_closing(binary_opening(d>.07,np.ones(4)),np.ones(7));l=np.flatnonzero(k[430:680])+430
  if len(l)>8 and l[-1]-l[0]>=9:obs.append([y,int(l[0]),int(l[-1])])
 return np.array(obs)
obs={i:edges(i)for i in train+reserve}
def project(i,P):
 q=cams[i];c=np.asarray(q['C']);f=np.asarray(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=P-c;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1)
# Rings share measured shaft shape at base but may vary along crown; top ring centered on measured antenna base.
s0=np.array([.95,.78,.58,.40,.22]);dx0=np.linspace(0,baseSpire[0]-center[0],len(s0)+2)[1:-1];dz0=np.linspace(0,baseSpire[1]-center[1],len(s0)+2)[1:-1];x0=np.r_[s0,dx0,dz0]
def geometry(x):
 scale,dx,dz=x.reshape(3,-1);ring=[P,P]
 for t,xx,zz in zip(scale,dx,dz):ring.append(center+(P-center)*t+[xx,zz])
 ring.append(baseSpire+(P-center)*.055);v=np.array([np.column_stack([p[:,0],np.full(len(p),y),p[:,1]])for y,p in zip(ys,ring)])
 return v
E=[]
for k in range(len(ys)):
 for j in range(len(P)):E.append((k*len(P)+j,k*len(P)+(j+1)%len(P)))
 if k:
  for j in range(len(P)):E.append(((k-1)*len(P)+j,k*len(P)+j))
E=np.array(E)
def pred(i,x):
 p=project(i,geometry(x).reshape(-1,3));a,b=p[E[:,0]],p[E[:,1]];Y=obs[i][:,0,None];den=b[:,1]-a[:,1];t=(Y-a[None,:,1])/np.where(abs(den)>1e-6,den,1e-6)[None,:];valid=(t>=0)&(t<=1)&(abs(den)>1e-6);X=a[None,:,0]+t*(b[None,:,0]-a[None,:,0]);lo=np.min(np.where(valid,X,np.inf),axis=1);hi=np.max(np.where(valid,X,-np.inf),axis=1);out=np.column_stack([lo,hi]);return np.nan_to_num(out,nan=550,posinf=550,neginf=550)
def objective(x):
 scale,dx,dz=x.reshape(3,-1)
 return np.r_[np.concatenate([(pred(i,x)-obs[i][:,1:]).ravel()for i in train]),(x-x0)*np.r_[np.full(5,5),np.full(10,.8)],np.diff(scale,2)*12,np.diff(dx,2)*3,np.diff(dz,2)*3,np.maximum(np.diff(np.r_[1.,scale,.055]),0)*50]
lo=np.r_[np.array([.55,.35,.18,.09,.06]),dx0-3,dz0-3];hi=np.r_[np.array([1.10,1.08,.95,.80,.65]),dx0+3,dz0+3]
sol=least_squares(objective,x0,bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=600).x;v=geometry(sol)
out={'limits':'Bounded six-sided roof ring silhouette fit to 12 training images. No underlying structural design inferred; actual ornamental geometry and roof surfaces remain approximated. Spire measured in earlier independent triangulation. Source pixels not used as texture here.','ringY':ys.tolist(),'ringsXYZ':v.tolist(),'spireTipXYZ':tip.tolist(),'rows':[]}
for i in train+reserve:
 e0=np.abs(pred(i,x0)-obs[i][:,1:]);e=np.abs(pred(i,sol)-obs[i][:,1:]);out['rows'].append({'row':i,'role':'train'if i in train else'reserve','samples':len(e),'initialCandidateMedianPx':float(np.median(e0)),'fittedMedianPx':float(np.median(e))});im=Image.open(path(i));d=ImageDraw.Draw(im);pp=project(i,v.reshape(-1,3))
 for a,b in E:d.line([tuple(pp[a]),tuple(pp[b])],fill='#50ec68',width=2)
 im.crop((390,100,710,325)).save(O/f'crown-outline-{i}-private.jpg',quality=94)
(O/'crown-profile-public.json').write_text(json.dumps(out,indent=2));print('scales/off',sol.reshape(3,-1))
for r in out['rows']:print(r['row'],r['role'],round(r['initialCandidateMedianPx'],2),'->',round(r['fittedMedianPx'],2))
