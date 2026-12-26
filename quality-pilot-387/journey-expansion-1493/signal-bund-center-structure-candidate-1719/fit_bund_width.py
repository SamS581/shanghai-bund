from pathlib import Path
import numpy as np,json
from scipy.spatial import ConvexHull
from scipy.optimize import least_squares
O=Path(__file__).resolve().parent;J=O.parent;A=O/'recovery-private';D=np.load(A/'landmark-triangles-private.npz');T=D['triangles'];M=json.load(open(A/'landmark-export-public.json'))['objects'];C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
data={};o=0
for m in M:
 n=m['triangles']
 if m['object'].startswith('873'):data[m['object']]=T[o:o+n][:,:,[0,2,1]]*[1,1,-1]
 o+=n
center=np.array([-296.1293945,573.4201660]);body=lambda k:any(t in k for t in ['main tower','corner wing','central upper shaft','terminal stone pier'])
cores={k:np.unique(v.reshape(-1,3),axis=0)for k,v in data.items() if body(k) and any(t in k for t in ['solid core','terminal stone pier'])}
raw=json.load(open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private/journey-registered-poses-1505-private.json'));R={x['id']:x for x in raw}
reserveids=['1145270468501751','1112185375156197','2248926842645933','1778329123243485']
def camera(i,kind):
 c=np.array(R[reserveids[i]]['candidateCameraLocalM'])if kind=='reserve' else C[i];f=np.array([-25.,-2.,5.])if kind=='west'else np.array([153.,16.,500.])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
 return c,f,r,u,(900,600,600)if kind=='west'else((800,650,410)if kind=='reserve'else(750,550,430))
def proj(q,cam):
 c,f,r,u,(W,H,F)=cam;p=q-c;z=p@f;return np.stack([W/2-.5+F*p@r/z,H/2-.5-F*p@u/z],-1)
def edges(i,kind,ys,param):
 s=param[0];shift=0 if len(param)==1 else param[1]; allpts=[]
 for v in cores.values():
  v=v.copy();v[:,[0,2]]=center+(v[:,[0,2]]-center)*s+np.array([-.196,-.981])*shift
  p=proj(v,camera(i,kind));p=p[ConvexHull(p).vertices];q=np.roll(p,-1,axis=0)
  vals=[]
  for y in ys:
   m=((p[:,1]<=y)&(q[:,1]>y))|((q[:,1]<=y)&(p[:,1]>y))
   x=p[m,0]+(q[m,0]-p[m,0])*(y-p[m,1])/(q[m,1]-p[m,1])
   vals.append((x.min(),x.max())if len(x)else(np.inf,-np.inf))
  allpts.append(vals)
 z=np.asarray(allpts)
 return np.stack([z[:,:,0].min(0),z[:,:,1].max(0)],-1)
# Clear source silhouette only; rows with vegetation, dome or roof occlusion omitted.
training={
 ('west',63):[[60,496,562],[75,496,562],[90,495,562]],
 ('west',64):[[60,506,573],[75,506,573],[90,505,572]],
 ('west',66):[[60,508,573],[75,508,573],[90,507,573]],
 ('west',67):[[60,517,584],[75,517,584],[90,None,583]],
 ('west',68):[[60,519,586],[75,519,586],[90,None,586]],
 ('west',69):[[60,523,590],[75,523,590],[90,None,589]],
 ('signal',55):[[280,254,293],[300,252,292],[320,250,291],[340,249,289]],
 ('signal',58):[[260,189,234],[280,185,233],[300,183,231],[320,180,229]]}
reserve={('reserve',2):[[310,208,256],[330,205,254],[350,203,252],[370,201,250]],('reserve',3):[[280,108,164],[290,105,162],[300,102,161]]}
def errors(param,d,detail=False):
 es=[];ds={}
 for (kind,i),p in d.items():
  q=np.array(p,dtype=float);pred=edges(i,kind,q[:,0],param);mask=np.isfinite(q[:,1:]);err=(pred-q[:,1:])[mask];es.extend(err);ds[f'{kind}{i}']={'predictions':pred.tolist(),'observed':p,'mae':float(np.abs(err).mean())}
 return (np.array(es),ds) if detail else np.array(es)
results={}
for name,init,bounds in [('baseline',[1],[[-2],[2]]),('scale',[.8],[[.55],[1.05]]),('scale_shift',[.8,0],[[.55,-8],[1.05,8]])]:
 p=np.array(init) if name=='baseline'else least_squares(lambda p:errors(p,training),init,bounds=bounds,loss='soft_l1',f_scale=2).x
 d={'params':p.tolist()}
 for lab,obs in [('train',training),('reserve',reserve)]:
  e,ds=errors(p,obs,True);d[lab]={'mae':float(abs(e).mean()),'median':float(np.median(abs(e))),'n':len(e),'details':ds}
 results[name]=d
 print(name,p,d['train']['mae'],d['reserve']['mae'],{k:v['mae']for k,v in d['reserve']['details'].items()})
json.dump(results,open(O/'bund-width-fit-private.json','w'),indent=2)
