"""Train-only manual rail top visible-edge rays intersect approximately
known 1.05m-raised ground plane. 2 train-role views reserved for geometry.
This measures candidate rail alignment, not exact mesh or survey."""
import numpy as np,json
from pathlib import Path
from scipy.interpolate import interp1d
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'west-join-rail-fit-1548';c=json.load(open(D/'rail-train-crops-1548-private.json'));g=json.load(open(P/'west-join-ground-1527/join-ground-1527-public.json'));base=np.array(g['baseXZ']);abc=np.array(g['planeABC']);z=np.load(P/'west-join-depth-1522/sweep-cross-supported-private.npz');path=z['C'][:,[0,2]];s=np.diff(path,axis=0);den=(s*s).sum(1);dist=np.sqrt(den);cum=np.r_[0,np.cumsum(dist)]
# Valid visible portions of black top rail in actual training source crop.
picks=[[(145,127),(177,132),(258,132)],[(105,107),(125,111),(326,91)],[(75,102),(122,102),(160,103)],[(156,117),(200,119),(278,116)],[(32,122),(118,134),(265,102)],[(95,118),(140,126),(227,114)],[(47,103),(76,108),(329,111)],[(128,100),(175,109),(290,117)]]
reserveViews={2,6};pts=[];rows=[]
for i,q in enumerate(c):
 C=np.array(q['C']);R=np.array(q['R']);v=np.array(picks[i],float);x=np.mod(v[:,0]+q['x0'],q['W']);y=v[:,1]+q['y0'];a=(x+.5)/q['W']*2*np.pi;e=(.5-(y+.5)/q['H'])*np.pi;ray=np.stack([np.sin(a)*np.cos(e),np.sin(e),-np.cos(a)*np.cos(e)],1)@R.T;n=(abc[0]*(C[0]-base[0])+abc[1]*(C[2]-base[1])+abc[2]+1.05-C[1]);d=n/(ray[:,1]-abc[0]*ray[:,0]-abc[1]*ray[:,2]);xyz=C+ray*d[:,None];q0=xyz[:,[0,2]]
 rel=q0[:,None]-path[:-1];u=np.clip((rel*s).sum(2)/den,0,1);dv=rel-u[...,None]*s;ii=np.argmin(np.linalg.norm(dv,axis=2),axis=1);ss=cum[ii]+u[np.arange(len(q0)),ii]*dist[ii];t=s[ii]/dist[ii,None];v0=dv[np.arange(len(q0)),ii];offset=v0[:,0]*t[:,1]-v0[:,1]*t[:,0]
 for j,(station,lateral) in enumerate(zip(ss,offset)):
  if d[j]>0 and 1<lateral<13:
   pts.append([station,lateral]);rows.append({'sourceIndex':i,'reservedGeometryView':i in reserveViews,'stationM':float(station),'offsetM':float(lateral),'xyz':xyz[j].tolist()})
Q=np.array(pts);reserve=np.array([q['reservedGeometryView']for q in rows]);assert len(Q)>15
# Piecewise linear offset with mild smoothness, 6 training views only.
kn=np.arange(27,92,10.);defInterp=lambda u,v:np.interp(u,kn,v)
def obj(x):return np.r_[defInterp(Q[~reserve,0],x)-Q[~reserve,1],.35*np.diff(x,2)]
x=least_squares(obj,np.full(len(kn),np.median(Q[~reserve,1])),loss='soft_l1',f_scale=.35,bounds=(1.,12.)).x
err=abs(defInterp(Q[:,0],x)-Q[:,1])
def met(sel):return {'count':int(sum(sel)),'medianM':float(np.median(err[sel])),'p90M':float(np.quantile(err[sel],.9))}
rep={'heightPriorAbovePlaneM':1.05,'trainingViews':6,'reservedGeometryViews':2,'fit':met(~reserve),'reserve':met(reserve),'stationKnotsM':kn.tolist(),'lateralKnotsM':x.tolist(),'observedTrainingOffsetRangeM':[float(Q[~reserve,1].min()),float(Q[~reserve,1].max())],'limits':'Manual rail top visible edge picks from TRAIN role imagery; height assumed from existing railing. Reserve is two entire geometry views, not appearance holdout photos. Approximate physical rail line, not measured fence section or safe navigation.'}
(D/'join-rail-1548-public.json').write_text(json.dumps(rep,indent=2));(D/'rail-manual-picks-1548-private.json').write_text(json.dumps({'picks':picks,'projectedPoints':rows},indent=2))
# Overlay approximate fitted line's projection on source crop.
I=Image.open('/tmp/join-rail-crops-1548.jpg').convert('RGB');d=ImageDraw.Draw(I)
sample=np.linspace(27,92,500);ii=np.clip(np.searchsorted(cum,sample,side='right')-1,0,len(s)-1);u=(sample-cum[ii])/dist[ii];u=np.clip(u,0,1);ref=path[ii]+s[ii]*u[:,None];t=s[ii]/dist[ii,None];normal=np.stack([t[:,1],-t[:,0]],1);xy=ref+normal*np.interp(sample,kn,x)[:,None];height=abc[0]*(xy[:,0]-base[0])+abc[1]*(xy[:,1]-base[1])+abc[2]+1.05;world=np.stack([xy[:,0],height,xy[:,1]],1)
for k,q in enumerate(c):
 a=np.array(q['C']);R=np.array(q['R']);rr=(world-a)@R;dep=np.linalg.norm(rr,axis=1);xx=(np.mod(np.arctan2(rr[:,0],-rr[:,2]),2*np.pi)*q['W']/(2*np.pi)-.5-q['x0']+q['W']/2)%q['W']-q['W']/2;yy=(.5-np.arcsin(rr[:,1]/dep)/np.pi)*q['H']-.5-q['y0'];x0=k%4*360;y0=k//4*320+20
 for j in range(len(rr)-1):
  if all(0<xx[m]<359 and 0<yy[m]<299 for m in [j,j+1]):d.line((x0+xx[j],y0+yy[j],x0+xx[j+1],y0+yy[j+1]),fill='#2fff8d',width=2)
 for xx0,yy0 in picks[k]:d.ellipse((x0+xx0-3,y0+yy0-3,x0+xx0+3,y0+yy0+3),outline='#ffb000'if k not in reserveViews else '#ff5cff',width=2)
I.save(D/'join-rail-proof-1548-private.jpg',quality=92);print(rep,flush=True)
