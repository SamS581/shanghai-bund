from fit_plaza import *
import warnings
from scipy.ndimage import map_coordinates,binary_erosion,label
from scipy.spatial import ConvexHull
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
r=json.load(open(O/'strip-fit-public.json'));x=r['paramsX_Z_theta_Length_Width_Y_SlopeAlong_SlopeAcross'];a=np.array(x[:2]);u=np.array([np.cos(x[2]),np.sin(x[2])]);v=np.array([-u[1],u[0]]);L,WW=x[3:5];Y,ds,dt=x[5:]
gco=np.array(gp['gradePlaneXZSlopeIntercept']);gcent=np.array(gp['gradePlaneCenterXYZ'])[[0,2]];hxz=np.array(gp['hullXZ']);hst=np.stack([(hxz-a)@u,(hxz-a)@v],-1)
# coordinates in strip aligned s,t
def xz(st):return a+st[...,0,None]*u+st[...,1,None]*v
def hull_dist(st):
 aa=hst; bb=np.roll(aa,-1,axis=0);d=bb-aa
 sgn=np.sign(np.sum(aa[:,0]*bb[:,1]-aa[:,1]*bb[:,0]))
 ds2=np.stack([(st[...,0]-q[0])*k[1]-(st[...,1]-q[1])*k[0] for q,k in zip(aa,d)],-1)*(-sgn)
 inside=np.all(ds2>=-1e-7,axis=-1)
 dist=[]
 for q,k in zip(aa,d):
  t=np.clip(np.sum((st-q)*k,axis=-1)/np.sum(k*k),0,1);dist.append(np.linalg.norm(st-q-t[...,None]*k,axis=-1))
 return np.where(inside,0,np.min(dist,axis=0))
def grade(st):
 z=xz(st); old=(z-gcent)@gco[:2]+gco[2];new=Y+ds*st[...,0]+dt*st[...,1]
 # Exact old measured grade inside hull, smooth 2.5m inferred blend; outside follows source-constrained strip plane.
 w=np.clip(hull_dist(st)/2.5,0,1);w=w*w*(3-2*w)
 return (1-w)*old+w*new
def xyz(st,off=0):
 z=xz(st);return np.stack([z[...,0],grade(st)+off,z[...,1]],-1)
files={f.stem:f for fo in [J/'original-panoramas-1497',J/'original-panoramas-1504'] for f in fo.glob('*.jpg')}
M=J/'west-full-masks-1564'
groups=[[54,56,60,62,64,66,68,70,72],[55,57,59,61,63,65,69,73]]
hold=[58,67,74]
def cam_image(i,native=False):
 with Image.open(files[cam[i]['id']])as im:
  if not native:im.draft('RGB',(1920,960))
  # PIL draft resolution available powers of 2
  a=np.asarray(im.convert('RGB'),dtype=np.uint8)
 lab=np.asarray(Image.open(M/f'camera-{i:02d}-labels.png'));st=np.asarray(Image.open(M/f'camera-{i:02d}-static.png'))>0
 if st.ndim>2:st=st[...,0]
 mask=binary_erosion(((lab==0)|(lab==1)|(lab==9))&st,structure=np.ones((3,3),bool),border_value=0)
 return a,mask
def proj(q,c,r,h,w):
 t=(q-c)@r;d=np.linalg.norm(t,axis=-1);m=(np.mod(np.arctan2(t[...,0],-t[...,2]),2*np.pi)*w/(2*np.pi)-.5);n=((.5-np.arcsin(t[...,1]/d)/np.pi)*h-.5)
 return n,m
def sample(q,i,im,mask):
 h,w=im.shape[:2];n,m=proj(q,C[i],R[i],h,w);mh,mw=mask.shape
 nn,mm=proj(q,C[i],R[i],mh,mw)
 valid=map_coordinates(mask.astype(np.uint8),[nn,mm],order=0,mode='wrap')>0
 # explicit angular limit avoids grazing projections to arbitrary distant colors.
 valid&=np.linalg.norm(q-C[i],axis=-1)<62.
 result=np.stack([map_coordinates(im[...,k], [n,m],order=1,mode='wrap')for k in range(3)],-1).astype(np.float32)/255
 result[~valid]=np.nan;return result
def aggregate(S):
 med=np.nanmedian(S,axis=0); err=np.mean(np.abs(S-med[None]),axis=-1); good=err<.085;cnt=good.sum(0); avg=np.nansum(np.where(good,err,np.nan),axis=0)/np.maximum(1,cnt)
 ix=np.where(good,err,999).argmin(0);shape=cnt.shape;sharp=S[ix,*np.indices(shape)]
 return med,sharp,cnt,avg
def combine(A,B):
 a,sa,ca,ea=aggregate(A);b,sb,cb,eb=aggregate(B);err=np.mean(abs(a-b),axis=-1);ok=(ca>=2)&(cb>=2)&(ea<.05)&(eb<.05)&(err<.075)
 rgb=np.nan_to_num(.35*sa+.35*sb+.15*a+.15*b)
 return rgb,ok,err,ca,cb
# Grid cell pitch 1m; sample every 12.5cm; use exact extent of measured strip inside.
# Strictly exclude landward area beyond s<=34.5 near service roadway; no inferred connection to stairs/ferry.
def scope(st):
 s=st[...,0];t=st[...,1]
 band=(s>=0)&(s<=L)&(t>=0)&(t<=WW)
 apron=(s>=-.5)&(s<=37)&(t>=-8.0)&(t<=5.15)&((s<=34.5)|(t>=0))
 return band|apron
if __name__=='__main__':
 # integer cells offset ST grid, center approx .125m pitch.
 s=np.arange(-.5,38.5,.125)+.0625;t=np.arange(-8,5.5,.125)+.0625;S,T=np.meshgrid(s,t);st=np.stack([S,T],-1);ss=scope(st)
 offs=np.array([-.48,-.32,-.16,0,.16,.32,.48]);q=np.stack([xyz(st,d)for d in offs])
 ims={};samples={}
 for i in sorted(sum(groups,[])+hold):
  im,m=cam_image(i);samples[i]=sample(q,i,im,m); print('camera',i,'sample',samples[i].shape,'valid',np.isfinite(samples[i][...,0]).mean(),flush=True)
 A=np.array([samples[i]for i in groups[0]]);B=np.array([samples[i]for i in groups[1]])
 rgb,ok,err,ca,cb=combine(A,B);ok&=ss
 np.savez_compressed(O/'grade-offset-sweep-private.npz',st=st,offsets=offs,rgb=rgb,ok=ok,err=err,ca=ca,cb=cb)
 rows=[];ns=39;nt=14
 for j in range(nt):
  for k in range(ns):
   s0=-.5+k;t0=-8+j;g=(S>=s0)&(S<s0+1)&(T>=t0)&(T<t0+1);g&=ss
   if not g.any():continue
   f=np.array([o[g].mean() for o in ok]);e=np.array([np.mean(z[g&o])if np.any(g&o)else .25 for z,o in zip(err,ok)])
   # score penalizes sparse support, avoids selecting false low error on few texels
   score=e+.10*(1-f);ix=int(np.argmin(score))
   rows.append({'cellST':[s0,t0],'coverageBase':float(f[3]),'scoreBase':float(score[3]),'bestOffsetM':float(offs[ix]),'bestCoverage':float(f[ix]),'scoreDeltaVsBase':float(score[3]-score[ix]),'baseMeanGroupRGBError':float(e[3]),'allScores':score.tolist()})
 rep={'offsetsM':offs.tolist(),'groups':groups,'refinedReserveIds':hold,'rows':rows,'limits':'Offset is diagnostic only; repeating patterns and pose/appearance errors permit ambiguity; not a height survey.'}
 (O/'grade-offset-sweep-public.json').write_text(json.dumps(rep,indent=2))
 print('base area',ok[3].sum()*.125**2,'all scope',ss.sum()*.125**2,'cells',len(rows),flush=True)
