from pathlib import Path
import sys,json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent/'signal-plaza-paving-bands-candidate'))
from sweep_surface import *
O=Path(__file__).resolve().parent
tar=json.load(open(O/'target-cameras-private.json'));targets=tar['targets'];F=tar['F']
rootobs={
'B':{61:[536,515],62:[537,528],64:[535,577],65:[535,568],66:[526,550],68:[535,516],69:[531,499]},
'C':{63:[543,555],64:[527,555],65:[530,540],66:[523,523],68:[537,501]},
'D':{57:[485,499],61:[499,518],62:[509,524],63:[533,538]},
'E':{55:[514,491],57:[522,504],61:[540,507],62:[542,505]},
'F':{54:[491,495],55:[495,496],57:[505,505],59:[514,497],60:[524,493],61:[525,491],62:[535,488],63:[540,483],65:[532,474]}}
tieobs={
'B':{61:[542,427],62:[541,435],64:[541,446],65:[539,449],66:[529,441],68:[535,427],69:[531,417]},
'C':{63:[546,443],64:[526,440],65:[529,438],66:[523,427],68:[535,417]},
'D':{57:[484,417],61:[510,425],62:[514,429],63:[534,435]},
'E':{55:[518,407],57:[523,415],59:[530,419],60:[532,423],61:[538,425],62:[542,419],63:[553,417],65:[538,414]},
'F':{54:[493,421],55:[495,420],57:[505,424],59:[514,419],60:[524,417],61:[525,415],62:[535,414],63:[537,411],65:[530,407]}}
# apparent oval pit widths (pixels measured against image; no assuming equal radius across trees)
widobs={
'B':{61:30,62:38,64:48,65:42,66:42,68:32,69:27},
'C':{63:37,64:44,65:39,66:34,68:26},
'D':{57:29,61:31,62:34,63:40},
'E':{55:20,57:27,61:27,62:29},
'F':{54:26,55:29,57:32,59:28,60:27,61:29,62:25,63:24,65:22}}
def proj(k,i,p):return projection(C[i],np.array(p),np.array(targets[k]),F)
def fit(k,obs):
 AA=[];BB=[]
 for i,(x,y)in obs.items():
  c=C[i];f,r,uu=basis(c,np.array(targets[k]));q=unit(f+(x-W/2+.5)*r/F-(y-H/2+.5)*uu/F);P=np.eye(3)-np.outer(q,q);AA.append(P);BB.append(P@c)
 p=np.linalg.lstsq(np.concatenate(AA),np.concatenate(BB),rcond=None)[0]
 opt=least_squares(lambda p:np.concatenate([proj(k,i,p)-xy for i,xy in obs.items()]),p,loss='soft_l1',f_scale=2.5)
 return opt.x,{i:float(np.linalg.norm(proj(k,i,opt.x)-xy)) for i,xy in obs.items()}
def terrain(p):
 st=np.array([(p[[0,2]]-a)@u,(p[[0,2]]-a)@v]);return float(grade(st)),st
def fitground(k,obs,p):
 def q(p2):
  v=np.array([p2[0],0,p2[1]]);v[1]=terrain(v)[0];return v
 opt=least_squares(lambda x:np.concatenate([proj(k,i,q(x))-xy for i,xy in obs.items()]),p[[0,2]],loss='soft_l1',f_scale=2.5)
 v=q(opt.x);return v,{i:float(np.linalg.norm(proj(k,i,v)-xy))for i,xy in obs.items()}
out={}
for k,obs in rootobs.items():
 p,e=fit(k,obs);g,eg=fitground(k,obs,p);tie,et=fit(k,tieobs[k]);# fit circle radius independent from apparent observed width in each image, local ground plane
 def width(rad,i):
  s=np.linspace(0,2*np.pi,80,endpoint=False);q=g+np.c_[np.cos(s)*rad,np.zeros(len(s)),np.sin(s)*rad];z=proj(k,i,q);return z[:,0].ptp() if hasattr(z[:,0],'ptp') else np.ptp(z[:,0])
 opt=least_squares(lambda r:np.array([width(r[0],i)-w for i,w in widobs[k].items()]),[.37],bounds=([.22],[.65]),loss='soft_l1',f_scale=2)
 rad=opt.x[0];loo={}
 for i in obs:
  lv,_=fitground(k,{j:xy for j,xy in obs.items() if j!=i},p);loo[i]=float(np.linalg.norm(proj(k,i,lv)-obs[i]))
 y,st=terrain(p)
 r={'freeRootXYZ':p.tolist(),'freeRootMedianPx':float(np.median(list(e.values()))),'freeRootResidualPx':e,'gradeRootXYZ':g.tolist(),'gradeRootMedianPx':float(np.median(list(eg.values()))),'gradeRootResidualPx':eg,'gradeVsFreeVerticalM':float(g[1]-p[1]),'gradeConstrainedLOOMedianPx':float(np.median(list(loo.values()))),'gradeConstrainedLOOPx':loo,'rootST':terrain(g)[1].tolist(),'tieXYZ':tie.tolist(),'tieMedianPx':float(np.median(list(et.values()))),'tieResidualPx':et,'tieHeightAboveGroundM':float(tie[1]-g[1]),'tieHorizontalLeanM':float(np.linalg.norm(tie[[0,2]]-g[[0,2]])),'radiusM':float(rad),'pitWidthMedianAbsResidualPx':float(np.median(np.abs(opt.fun)))}
 out[k]=r;print(k,{j:v for j,v in r.items()if isinstance(v,(float,list))},flush=True)
 for i in tar['indices'][k]:
  im=Image.open(O/f'{k}-{i}-source-private.jpg');dr=ImageDraw.Draw(im)
  x,y=proj(k,i,g);dr.ellipse((x-4,y-4,x+4,y+4),outline='red',width=2)
  theta=np.linspace(0,2*np.pi,60);pts=proj(k,i,g+np.c_[rad*np.cos(theta),np.zeros(len(theta)),rad*np.sin(theta)]);dr.line([tuple(q)for q in pts],fill='lime',width=2)
  x,y=proj(k,i,tie);dr.ellipse((x-4,y-4,x+4,y+4),outline='orange',width=2);dr.line([tuple(proj(k,i,g)),tuple([x,y])],fill='cyan',width=2)
  im.save(O/f'{k}-{i}-anchor-overlay-private.jpg')
(O/'tree-anchor-fits-public.json').write_text(json.dumps(out,indent=2))
(O/'tree-anchor-observations-private.json').write_text(json.dumps({'rootobs':rootobs,'tieobs':tieobs,'widobs':widobs},indent=2))
