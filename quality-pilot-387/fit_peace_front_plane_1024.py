"""Fit the Peace Hotel's actual east wall plane by native multi-view
photometric correspondence, rather than stretching the old mapped box.
All masks and fitting use original training only. Geometry candidate still
requires independent verification and no unseen facade claim."""
import json,numpy as np,cv2
from pathlib import Path
from scipy.optimize import minimize
from PIL import Image,ImageDraw
cv2.setNumThreads(1);p=Path(__file__).resolve().parent/'peace-body-1022';Q={x['name']:x for x in json.load(open(p/'views-1022-private.json'))};polys={
'train--136':[(506,423),(779,431),(791,756),(506,787)],
'train--114':[(519,421),(757,437),(771,749),(519,781)],
'train--95':[(528,428),(728,459),(740,742),(526,757)],
'train--75':[(547,434),(700,462),(712,704),(547,727)]}
src=[]
for k,poly in polys.items():
 q=Q[k];I=np.array(Image.open(p/(k+'-private.png')).convert('RGB'));H,W=q['shape'];g=cv2.cvtColor(I,cv2.COLOR_RGB2GRAY).astype('f4')/255.;mu=cv2.GaussianBlur(g,(0,0),6);sd=np.sqrt(np.maximum(cv2.GaussianBlur(g*g,(0,0),6)-mu*mu,0)+.002)
 F=np.stack([np.clip((g-mu)/sd,-3,3),g],-1);M=np.zeros((H,W),'u1');cv2.fillPoly(M,[np.array(poly,'i4')],1);M=cv2.erode(M,np.ones((7,7),'u1'))
 src.append({'k':k,'C':np.array(q['C']),'R':np.array(q['R']),'F':q['F'],'G':F,'I':I,'M':M})
# Fixed world patches here deliberately inside the broad facade, not upper
# roofs or street-level arches. Same world domain used for all candidates.
Z,Y=np.meshgrid(np.linspace(-166,-150,144),np.linspace(34,8,228));shape=Z.shape
def samples(par,grid=(Z,Y),color=False):
 z,y=grid;x=par[0]+par[1]*(z+158)+par[2]*(y-20);P=np.stack([x,y,z],-1);A=[];B=[]
 for a in src:
  V=(P-a['C'])@a['R'].T;h,w=a['M'].shape;u=(a['F']*V[...,0]/V[...,2]+w/2-.5).astype('f4');v=(a['F']*V[...,1]/V[...,2]+h/2-.5).astype('f4')
  A.append(cv2.remap(a['I'] if color else a['G'],u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT));B.append(cv2.remap(a['M'],u,v,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0)
 return np.stack(A),np.stack(B)
def score(par,details=False):
 A,M=samples(par);loss=[];cov=[]
 for i in range(len(src)):
  for j in range(i+1,len(src)):
   mask=M[i]&M[j];n=mask.sum()
   if n<2000:return 10.
   e=np.abs(A[i]-A[j]);r=.82*np.minimum(e[...,0],2.5)+.18*np.minimum(e[...,1]*4,2.5)
   loss.append(float(r[mask].mean()));cov.append(float(mask.mean()))
 score=float(np.mean(loss)+.22*(1-np.mean(cov)))
 return {'score':score,'pairLoss':loss,'pairCoverage':cov} if details else score
# Freeze wall vertical; slope in z can refine modestly (rather than changing
# the structure based on apparent perspective); known mass x about -79.8.
base=np.array([-79.8,.018,0.]);tested=[]
for x in np.arange(-85.,-73.9,.5):
 for k in np.arange(-.12,.121,.04):
  s=score([x,k,0]);tested.append((s,x,k))
best=min(tested);res=minimize(lambda z:score([z[0],z[1],0.]),[best[1],best[2]],method='Powell',bounds=[(-85,-74),(-.17,.17)],options={'xtol':.01,'ftol':.0002,'maxiter':16})
candidate=np.array([res.x[0],res.x[1],0.]);print('base',base,score(base,True),'candidate',candidate,score(candidate,True),flush=True)
# Bake comparison at same fixed rectangular patch, no averaging of blurred
# ornaments; display each independent rectified source side by side.
grid=Image.new('RGB',(4*288,2*456));D=ImageDraw.Draw(grid)
for j,par in enumerate([base,candidate]):
 A,M=samples(par,color=True)
 for i,a in enumerate(A):
  I=a.copy();I[~M[i]]=0;im=Image.fromarray(I).resize((288,456));grid.paste(im,(i*288,j*456));D.text((i*288+3,j*456+3),f'{src[i]["k"]} {"old" if j==0 else "fitted"}',fill='white',stroke_width=2,stroke_fill='black')
grid.save(p/'plane-fit-1024-proof-private.jpg',quality=94)
rep={'basePlaneXAtZMinus158M':float(base[0]),'baseDxDz':float(base[1]),'fittedPlaneXAtZMinus158M':float(candidate[0]),'fittedDxDz':float(candidate[1]),'base':score(base,True),'candidate':score(candidate,True),'sourcePolygons':polys,'fixedWorldPatchYZ':[[8,34],[-166,-150]],'limits':'Photometric alignment on training crop masks only; wall vertical constraint, calibrated cameras. No independent heldout fit or actual rendered quality yet.'}
(p/'plane-fit-1024-public.json').write_text(json.dumps(rep,indent=2))
