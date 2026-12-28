"""Refine two towers over an independently mapped shared podium with strict
footprint containment and a separate known Magnolia roof as pose anchor.
Median training anchor offset removes shared datum ambiguity; holdout
target marks never calibrate the camera. Source geometry remains approximate."""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import Delaunay
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');C=np.load(R.parent/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-missing-skyline-camera-private.json'))};Q=json.load(open(R/'northern-missing-skyline-textured-candidates-private.json'));q=next(v for v in Q if v['publicOSMWay']==1561003242);P=np.array(q['baseWithoutClosingVertex']);tower_height=q["height"];center=P.mean(0);_,_,axis=np.linalg.svd(P-center,full_matrices=False);coords=(P-center)@axis.T;half=np.ptp(coords,axis=0)*.5
M=json.load(open(R/'northern-skyline-twin-roof-marks-private.json'));tr={int(i):v for i,v in M['train'].items()};rv={int(i):v for i,v in M['reserve'].items()}
anchor=np.asarray(json.load(open(R/'northern-skyline-independent-magnolia-roof-private.json'))['roof'])[:,[0,2,1]]*[1,1,-1]
def proj_raw(i,P):
 q=cs[i];v=(P-C[i])@np.array(q['cameraFrame']).T;return np.array(q['principal'])+q['focalPx']*v[:,:2]/v[:,2,None]
off={};src_bounds={}
for i,q in cs.items():
 uv=proj_raw(i,anchor);p=np.array([(uv[:,0].min()+uv[:,0].max())*.5,uv[:,1].min()])
 a=np.asarray(Image.open(R/f"northern-missing-skyline-{q['part']}{i}-private.jpg")).astype(float);m=(a[:160,:,0]<180)&((a[:160,:,0]-a[:160,:,2])<36);x0=max(0,int(p[0]-75));x1=min(1500,int(p[0]+75))
 env=np.array([next((y for y in range(10,155)if m[y:y+5,x].sum()>=4),160)for x in range(x0,x1)])
 z=env.min();xs=np.where(env<z+7)[0]+x0;assert 10<len(xs)<85;src=np.array([(xs.min()+xs.max())*.5,z]);off[i]=src-p;src_bounds[i]=[float(xs.min()),float(xs.max()),float(z)]
datum=np.median([off[i]for i in tr],axis=0);offset={i:v-datum for i,v in off.items()}
def project(i,P):return proj_raw(i,P)+offset[i]
def polygon(p):
 fx,fy,h,w,d=p;x=fx*(half[0]-w/2-.65);y=fy*(half[1]-d/2-.65)
 xy=(np.array([[x-w/2,y-d/2],[x+w/2,y-d/2],[x+w/2,y+d/2],[x-w/2,y+d/2]])@axis)+center
 return xy,np.c_[xy[:,0],np.full(4,h),-xy[:,1]],[x,y,w,d]
def pred(i,p):
 xy,V,_=polygon(p);v=project(i,V);return np.array([v[:,0].min(),v[:,0].max(),v[:,1].min()])
def residual(p,rows,k):return np.concatenate([pred(i,p)-v[k]for i,v in rows.items()])
def overlap(a,b):
 x,y,w,d=polygon(a)[2];X,Y,W,D=polygon(b)[2];a=np.array([x,y]);b=np.array([X,Y]);w=np.array([w,d]);d=np.array([W,D]);return np.maximum(0,np.minimum(a+w/2,b+d/2)-np.maximum(a-w/2,b-d/2)).prod()
def gap(a,b):
 x,y,w,d=polygon(a)[2];X,Y,W,D=polygon(b)[2];return max(abs(x-X)-(w+W)/2,abs(y-Y)-(d+D)/2)
def cost(p):
 a,b=p[:5],p[5:];return np.r_[residual(a,tr,0),residual(b,tr,1),(a[3:]-[27,26])/15,(b[3:]-[27,26])/15,(a[2]-tower_height)/20,(b[2]-tower_height)/20,overlap(a,b)*.1,max(0,3-gap(a,b))*2]
lo=np.tile([-1,-1,80,12,10],2);hi=np.tile([1,1,155,min(45,2*half[0]-1.4),min(43,2*half[1]-1.4)],2);sol=[]
for x in [-.8,.8]:
 for y in [-.8,.8]:
  initial=[x,y,tower_height,26,25,-x,-y,tower_height,26,25]
  sol.append(least_squares(cost,initial,bounds=(lo,hi),loss='soft_l1',f_scale=1.,max_nfev=250))
o=min(sol,key=lambda o:np.linalg.norm(o.fun));A,B=o.x[:5],o.x[5:];out=[]
for k,p in enumerate([A,B]):
 xy,V,_=polygon(p);res=abs(residual(p,rv,k));raw=np.concatenate([proj_raw(i,V)[0]*0 for i in []])if False else []
 contain=Delaunay(P).find_simplex(xy)>=0;assert contain.all()
 out.append(dict(tower=k,base=xy.tolist(),roof=V.tolist(),parameters=p.tolist(),trainingMedianPx=float(np.median(abs(residual(p,tr,k)))),reservedErrorsPx=res.reshape(-1,3).tolist(),reserveMedianPx=float(np.median(res)),reserveWorstPx=float(res.max()),insideMapFootprintVertices=int(contain.sum())))
 print(k,'train median',out[-1]['trainingMedianPx'],'reserve median',out[-1]['reserveMedianPx'],'worst',out[-1]['reserveWorstPx'],'inside',contain.sum(),flush=True)
d=dict(towers=out,footprintOverlapM2=float(overlap(A,B)),footprintGapM=float(gap(A,B)),sharedMappedFootprint=P.tolist(),independentAnchorOffsets={i:offset[i].tolist()for i in cs},anchorDatum=datum.tolist(),anchorSourceBounds=src_bounds,limits='Strictly contained nonoverlapping rectangular masses. Camera drift correction based only on independent known Magnolia roof relative to training median. Approximate geometry; actual views and texture evidence required.')
(R/'northern-skyline-twin-strict-anchor-fit-private.json').write_text(json.dumps(d,indent=2));print('overlap',d['footprintOverlapM2'],'gap',d['footprintGapM'],'anchor offsets',{i:np.round(v,1).tolist()for i,v in offset.items()})
