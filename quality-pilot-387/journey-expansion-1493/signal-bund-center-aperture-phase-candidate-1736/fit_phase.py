from pathlib import Path
import numpy as np,json,subprocess,struct,ast
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion,map_coordinates
from scipy.spatial import ConvexHull
O=Path(__file__).resolve().parent;J=O.parent;B=J/'signal-bund-center-structure-candidate-1719';A=B/'recovery-private';P=J/'signal-bund-center-large-aperture-candidate-1735';Q=J/'signal-bund-center-material-candidate-1722/bake_bund_atlas.py'
POLY=next(ast.literal_eval(x.value)for x in ast.parse(Q.read_text()).body if isinstance(x,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='POLY'for t in x.targets))
D=np.load(A/'landmark-triangles-private.npz');oldT=D['triangles'];oldM=json.load(open(A/'landmark-export-public.json'))['objects'];Tnew=np.load(B/'bund-body-candidate-private.npz')['triangles'];M={x['object']:x for x in json.load(open(B/'bund-body-index-private.json'))};L=[];I=[];off=0
# Exact old neighboring geometry and affine solid body; old relief excluded in this visibility fit.
for m in oldM:
 n=m['triangles'];name=m['object'];q=oldT[off:off+n];label=-1
 if name in M:
  r=M[name];q=Tnew[r['start']:r['start']+n];label=1 if r['modified']else -1
  if r['modified']and 'relief'in name:off+=n;continue
 L.append(q);I.append(np.full(n,label,np.int32));off+=n
T=np.concatenate(L);ID=np.concatenate(I);C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
f=np.array([-25.,-2.,5.]);f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
def project(q,i):
 p=q[..., [0,2,1]]*[1,1,-1]-C[i];z=p@f;return np.stack([449.5+600*p@r/z,299.5-600*p@u/z,z],-1)
def prep(i):
 poly=POLY[i];x0=min(x for x,y in poly)-4;x1=max(x for x,y in poly)+5;y0=min(y for x,y in poly)-4;y1=max(y for x,y in poly)+5;w=x1-x0;h=y1-y0;p=project(T,i)
 good=(p[:,:,2].min(1)>0)&(p[:,:,0].max(1)>=x0)&(p[:,:,0].min(1)<x1)&(p[:,:,1].max(1)>=y0)&(p[:,:,1].min(1)<y1)
 arr=np.empty(good.sum(),dtype=[('v','<f4',(9,)),('id','<i4')]);arr['v']=p[good].reshape(-1,9);arr['id']=ID[good];b=subprocess.check_output(['/tmp/raster_bund1722',str(x0),str(y0),str(w),str(h)],input=struct.pack('<I',len(arr))+arr.tobytes());z=np.frombuffer(b[:4*w*h],dtype='<f4').reshape(h,w);idx=np.frombuffer(b[4*w*h:],dtype='<i4').reshape(h,w)
 # native source crop at 3x perspective samples; evaluate luminance clusters only inside known static tower polygon.
 native=np.asarray(Image.open(P/f'source{i}-native-bund-private.png').convert('RGB')).astype(float);gray=native@np.array([.2126,.7152,.0722]);sat=(native.max(2)-native.min(2))/(native.max(2)+1)
 pm=Image.new('L',(native.shape[1],native.shape[0]));ImageDraw.Draw(pm).polygon([((x+.5-470)*3-.5,(y+.5+30)*3-.5)for x,y in poly],fill=1);sem=binary_erosion(np.asarray(pm)>0,iterations=3)&(sat<.24)
 vals=gray[sem];c=np.percentile(vals,[25,75])
 for k in range(20):
  g=np.argmin(abs(vals[:,None]-c),axis=1);c=np.array([vals[g==t].mean()for t in [0,1]])
 return {'i':i,'rect':(x0,y0,x1,y1),'z':z,'ids':idx,'sem':sem,'gray':gray,'threshold':float(c.mean())}
views=[prep(i)for i in POLY]
base=json.load(open(P/'large-aperture-facade-aggregate-public.json'))['faces']
def rects(face,z0,z1):
 kind='main'if 'main tower'in face['core']else('wing'if 'corner wing'in face['core']else'shaft');lev=face['stories'];pitch=face['storyPitchM'];out=[]
 for bi,(u,w,mode)in enumerate(face['bayCenterFractions']):
  if kind=='shaft' and mode=='long':out.append([u-w/2,u+w/2,z0+.75,z1-1.65]);continue
  k=0
  while k<lev:
   if mode=='slot':group=2 if (k+bi)%5 in (1,2,3)and k+1<lev else 1
   elif mode=='tall':group=2 if (k+bi)%4 in (1,2)and k+1<lev else 1
   else:group=1
   lo=z0+k*pitch;hi=z0+(k+group)*pitch;pad=.45 if kind=='main'else(.62 if kind=='wing'else .38)
   if group>1:pad=.48
   if kind=='wing':pad=.72
   out.append([u-w/2,u+w/2,lo+pad,hi-pad]);k+=group
 return np.array(out)
def sample(face):
 m=M[face['core']];t=Tnew[m['start']:m['start']+m['count']];xy=np.unique(t.reshape(-1,3)[:,:2],axis=0);xy=xy[ConvexHull(xy).vertices];z0=float(t[:,:,2].min());z1=float(t[:,:,2].max());j=face['side'];a,b=xy[j],xy[(j+1)%4];e=b-a;L=np.linalg.norm(e)
 n=np.array([e[1],-e[0]])/L;U,Z=np.meshgrid((np.arange(int(np.ceil(L/.4)))+.5)/int(np.ceil(L/.4)),np.arange(max(z0+.2,105),z1,.4));p=np.column_stack([a+U.ravel()[:,None]*e+n*.035,Z.ravel()]);masks=[]
 for v in views:
  i=v['i'];pr=project(p,i);x,y,z=pr.T;x0,y0,x1,y1=v['rect'];xx=np.rint(x-x0).astype(int);yy=np.rint(y-y0).astype(int);inside=(xx>=0)&(xx<x1-x0)&(yy>=0)&(yy<y1-y0);xc=np.clip(xx,0,x1-x0-1);yc=np.clip(yy,0,y1-y0-1)
  c=C[i][[0,2,1]]*[1,-1,1];obli=(c[:2]-p[:,:2])@n/np.linalg.norm(c[:2]-p[:,:2],axis=1)
  X=(x+.5-470)*3-.5;Y=(y+.5+30)*3-.5;ix=np.clip(np.rint(X).astype(int),0,v['sem'].shape[1]-1);iy=np.clip(np.rint(Y).astype(int),0,v['sem'].shape[0]-1)
  ok=inside&(v['ids'][yc,xc]==1)&(np.abs(z-v['z'][yc,xc])<1.)&(obli>.22)&v['sem'][iy,ix]
  lum=map_coordinates(v['gray'],[Y,X],order=1,mode='nearest');masks.append((i,U.ravel()[ok],Z.ravel()[ok],lum[ok]<v['threshold']))
 return masks,rects(face,z0,z1),L,z0,z1
def mask_rect(U,Z,rect,dx,dz):
 hit=np.zeros(len(U),bool)
 for a,b,c,d in rect:hit|=(U>=a+dx)&(U<=b+dx)&(Z>=c+dz)&(Z<=d+dz)
 return hit
def score(pred,obs):
 inter=(pred&obs).sum();return float(2*inter/max(1,pred.sum()+obs.sum()))
report=[];phases={}
for face in base:
 if 'main tower' not in face['core'] and 'central upper shaft'not in face['core']:continue
 masks,rect,L,z0,z1=sample(face);masks=[m for m in masks if len(m[1])>=60]
 if len(masks)<3:continue
 # Bound horizontal shift to 1.2m, vertical shift to +/-1.6m. All candidates preserve bay widths and story count.
 dxmax=min(.05,1.2/L);dzz=1.6
 grid=[(float(dx),float(dz))for dx in np.linspace(-dxmax,dxmax,9)for dz in np.linspace(-dzz,dzz,9)]
 scores=np.array([[score(mask_rect(u,z,rect,dx,dz),obs)for i,u,z,obs in masks]for dx,dz in grid])
 baseidx=grid.index((0.,0.));pen=np.array([.01*(abs(dx)/dxmax+abs(dz)/dzz)for dx,dz in grid]);best=int(np.argmax(scores.mean(1)-pen));loo=[];gains=[]
 for k in range(len(masks)):
  others=[j for j in range(len(masks))if j!=k];b=int(np.argmax(scores[:,others].mean(1)-pen));loo.append(grid[b]);gains.append(float(scores[b,k]-scores[baseidx,k]))
 dx,dz=grid[best];gain=scores[best].mean()-scores[baseidx].mean()
 # Select only stable multi-camera gains, not boundary max without cross-view improvement.
 accept=bool(gain>.025 and np.mean(gains)>.012 and sum(g>0 for g in gains)>=int(np.ceil(.66*len(gains))))
 key=face['core']+'|'+str(face['side']);report.append({'face':key,'views':[int(m[0])for m in masks],'samples':[len(m[1])for m in masks],'baseF1':float(scores[baseidx].mean()),'fitF1':float(scores[best].mean()),'phaseU':dx,'phaseZ':dz,'meanLeaveOneCameraOutGain':float(np.mean(gains)),'leaveOneOutGains':gains,'leaveOneOutPhases':loo,'accepted':accept})
 if accept:phases[key]=[dx,dz]
 print(key, 'n', [len(m[1])for m in masks], 'gain',round(gain,3), 'LOO',np.round(gains,3), 'phase',grid[best], 'accept',accept,flush=True)
json.dump({'fitFaces':report,'selectedPhases':phases,'limits':'Train only, photometric dark proxy based on per-view two-cluster brightness, exact body depth/obliquity and source mask, high-res image sample; no reserve fitting. Samples are autocorrelated; leave-one-camera-out probes stability, not independent wide baseline. Only bounded coherent phase shifts; no window count/width optimized from reserve.'},open(O/'phase-fit-aggregate-public.json','w'),indent=2)
