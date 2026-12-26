"""Constrained rail geometry experiment: solve straight horizontal foot
line and top relation using prior measured upper-floor profile; free
3D intersection was ill-conditioned. Reserve two image views."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
p=Path(__file__).resolve().parent;J=p/'journey-expansion-1493';D=J/'signal-rail-source-align-1654';O=J/'signal-landward-rail-fit-1655';O.mkdir(exist_ok=True)
A=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=A['C'];meta=json.load(open(D/'near-camera-targets-private.json'));obs={int(k):v for k,v in json.load(open(D/'rail-observations-private.json')).items()};g=np.load(J/'west-full-ground-hires-1573/full-west-ground-mesh-private.npz');sta=g['stations'];V=g['V'].reshape(len(sta),len(g['lateral']),3);center=V[:,16,:];nmask=(sta>=228)&(sta<=275);Cpath=center[nmask][:,[0,2]];Spath=sta[nmask];Ypath=center[nmask][:,1]+.035
def unit(x):return x/max(1e-10,np.linalg.norm(x))
def basis(i):
 c=C[i];q=meta[str(i)];f=unit(np.array(q['target'])-c);r=unit(np.cross(f,[0,1,0]));u=np.cross(r,f);return f,r,u,float(q['focal'])
def ray(i,x,y):
 f,r,u,F=basis(i);return unit(f+(x+.5-540)/F*r+(360-y-.5)/F*u)
def nearby(q):
 a=Cpath[:-1];d=np.diff(Cpath,axis=0);t=np.clip(np.sum((q-a)*d,axis=1)/np.sum(d*d,axis=1),0,1);j=np.argmin(np.linalg.norm(a+t[:,None]*d-q,axis=1));return float(Spath[j]+t[j]*(Spath[j+1]-Spath[j]))
def world_at(i,pix,height):
 d=ray(i,*pix);st0=meta[str(i)]['station'];c=C[i]
 for k in range(5):
  y=np.interp(st0,Spath,Ypath)+height;t=(y-c[1])/d[1];q=c+d*t;st0=nearby(q[[0,2]])
 return q
def proj(i,q):
 f,r,u,F=basis(i);q=np.asarray(q);d=q-C[i];z=d@f;return np.stack([F*(d@r)/z+539.5,359.5-F*(d@u)/z],axis=-1),z
train=[64,65,67];hold=[66,68];ref=np.array([204.,540.]);rays={(i,k):np.array(obs[i][k])for i in obs for k in ('top','foot')}
P=np.array([world_at(i,p,.12)[[0,2]]for i in train for p in obs[i]['foot']]);q0=P.mean(0);_,_,vv=np.linalg.svd(P-q0);direction=vv[0];direction*=1 if direction[1]>0 else -1;theta=np.arctan2(direction[1],direction[0]);norm=np.array([-np.sin(theta),np.cos(theta)]);off=np.dot(q0-ref,norm)
# Optimize bounded top height and lean relation; both foot and top
# image observations are compared to the projected physical polyline.
SS=np.linspace(228,275,190)
def sections(x):
 theta,off,h,lean=x;di=np.array([np.cos(theta),np.sin(theta)]);n=np.array([-di[1],di[0]]);q=ref+n*off
 fo=[];to=[];lats=[]
 for st in SS:
  cc=np.array([np.interp(st,sta,center[:,i])for i in range(3)]);w=np.array([np.interp(st,sta,V[:,-1,i])for i in range(3)]);u=unit((w-cc)[[0,2]]);a=np.linalg.lstsq(np.stack([di,-u],axis=1),cc[[0,2]]-q,rcond=None)[0];x0=q+a[0]*di;Y=cc[1]+.035+.12;fo.append([x0[0],Y,x0[1]]);x1=x0-lean*u;to.append([x1[0],Y+h,x1[1]]);lats.append(a[1])
 return np.array(fo),np.array(to),np.array(lats)
def errors(x,ids,mode=None):
 f,t,_=sections(x);rr=[]
 for i in ids:
  for k,Q in [('foot',f),('top',t)]:
   if mode and k!=mode:continue
   xy,z=proj(i,Q);xy=xy[z>.45];a=xy[:-1];b=xy[1:];d=b-a;den=(d*d).sum(1)
   for p0 in rays[(i,k)]:
    r0=p0-a;t0=np.clip(np.sum(r0*d,axis=1)/np.maximum(den,1e-6),0,1);r=np.min(np.linalg.norm(r0-t0[:,None]*d,axis=1));rr.append(r)
 return np.array(rr)
x0=[theta,off,1.0,.21];lb=[theta-.35,off-1.8,.75,-.05];ub=[theta+.35,off+1.8,1.25,.45]
r=least_squares(lambda x:errors(x,train),x0,bounds=(lb,ub),loss='soft_l1',f_scale=4,max_nfev=55)
x=r.x;fit=errors(x,train);h=errors(x,hold)
# Compare against existing eight-meter chart rail (same camera geometry)
def previous_err(i,k):
 q=V[:, -1,:].copy();q[:,1]+=.12+.035+(1.0 if k=='top'else 0.);xy,z=proj(i,q);xy=xy[z>.45];a=xy[:-1];b=xy[1:];d=b-a
 return [float(np.min(np.linalg.norm(p0-a-np.clip(np.sum((p0-a)*d,axis=1)/np.maximum((d*d).sum(1),1e-6),0,1)[:,None]*d,axis=1)))for p0 in rays[(i,k)]]
before=[e for i in hold for k in ('foot','top')for e in previous_err(i,k)]
f,t,lat=sections(x);select=(SS>=237)&(SS<=259);rep={'fitTrainingCameras':train,'reserveGeometryTrainingCameras':hold,'parameterVector':x.tolist(),'footTopHeightM':float(x[2]),'topLeanTowardPromenadeM':float(x[3]),'medianTrainPx':float(np.median(fit)),'medianReservePx':float(np.median(h)),'priorEightMeterRailReserveMedianPx':float(np.median(before)),'sections':[{'stationM':float(s0),'footXYZ':a.tolist(),'topXYZ':b.tolist(),'footLateralM':float(c)}for s0,a,b,c in zip(SS[select],f[select],t[select],lat[select])],'limits':'Actual source manual top/foot image line picks; prior upper chart profile imposes vertical grade, curb height .12m inferred; independent fit cameras 66/68 held out from this geometric adjustment only, not wholly withheld photos. Fit is local straight rail interval; nearby notch/stair and kiosk boundary transition not validated. No entire route width claim.'}
(O/'rail-constrained-fit-public.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items()if k!='sections'});print('range',float(lat[select].min()),float(lat[select].max()))
