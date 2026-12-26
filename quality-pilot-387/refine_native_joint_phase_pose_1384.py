"""Refine near camera georegistration using actual rectangular ground-grid
line observations PLUS independent physical fixture controls. Fixed pitches
from 1382. Train on alternate spatial line indices, reserve other line
groups and fixture points. Do not fit or inspect appearance reserve photos.
No exact absolute lattice placement claim unless independently supported."""
import json,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/north-context-1016/active-day-1104/day-coverage-1342/sfm-1349');d=p/'native-joints-1381';o=d/'rectangle-fit-1382';Q=json.load(open(d/'segments-1381-private.json'));J=json.load(open(p/'fixture-fit-1380/poses-1380-private.json'))['poses'];B=json.load(open(o/'rectangular-joints-1382-public.json'));theta=B['orientationRadians'];axes=np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]]);pitch=np.asarray([z['pitchM'] for z in B['axes']]);phase=np.asarray([z['phase'] for z in B['axes']]);assert all(z['qualifiedPitch'] for z in B['axes'])
# Reuse original measured 1369 geometry and training/fixture reserve maps.
# Execute only definitions, not previous optimization or output writes.
src=Path('quality-pilot-387/calibrate_new_day_fixture_controls_1369.py').read_text();scope={};exec(compile(src[:src.index('rows=[];poses=')],'fixture-controls','exec'),scope);P=scope['P'];S=scope['S'];gy=scope['gy']
uv={0:[[486.6,147.5],[357.4,172.6],[307,181.8]],1:[[401.4,157],[302.4,173.6],[258.5,182.0]],2:[[369,156],[278.,172.2],[233.3,180]],3:[[310.8,135],[213.5,172.2],[182.5,182]],4:[[336.5,131.2],[236,173.5],[200.,184]],5:[[401.5,127.6],[281.6,179.3],[251.2,192.8]]};caps={0:[490.8,202.7],1:[403.3,203],2:[371.4,200],3:[312.7,218.4],4:[339.5,220],5:[408.4,231.5]};mag={0:[330,157.4],1:[280.3,158.9],2:[257,156.8],3:[265.1,168.6],4:[287.9,168.4],5:[337,175.5]}
W,H=768,576
def project(X,C,R,K,D,radial=True):
 Y=(X-C)@R.T;v=Y[:,:2]/np.maximum(Y[:,2,None],.01)
 if radial:
  r2=(v*v).sum(1);v*=1+D[0]*r2[:,None]+D[1]*r2[:,None]**2
 return v*K[:2]+K[2:]
def ground(uv,C,R,K):
 r=np.c_[(uv[:,0]-K[2])/K[0],(uv[:,1]-K[3])/K[1],np.ones(len(uv))]@R;t=(C[1]-gy(C[0],C[2]))/np.maximum(-r[:,1],.02)
 # Fixed actual modeled pavement surface, not a per-camera depth fit.
 for k in range(4):
  X=C+r*t[:,None];t=(C[1]-gy(X[:,0],X[:,2]))/np.maximum(-r[:,1],.02)
 return (C+r*t[:,None])[:,[0,2]]
def residual(x,ax):return ((x/pitch[ax]-phase[ax]+.5)%1-.5)*pitch[ax]
rows=[];poses=dict(J);proof=Image.new('RGB',(3*512,3*415),'#222');dr=ImageDraw.Draw(proof)
for kk,name in enumerate(sorted({q['camera'] for q in Q})):
 q=J[name];k=Path(name).stem.split('-')[-1];C=np.array(q['C']);R=np.array(q['R']);K=np.asarray(q['Knormalized'])*[W,H,W,H];D=np.array(q['radial'])
 if 'old-' in name:
  i=int(k);U={'6t':list(np.array(uv[i][0])*1.5),'7t':list(np.array(uv[i][1])*1.5),'6b':list(np.array(caps[i])*1.5),'magnolia':list(np.array(mag[i])*1.5)};V={'8t':list(np.array(uv[i][2])*1.5)}
 else:U,V=S[k]
 A=np.array([P[k] for k in U]);B0=np.array([P[k] for k in V]);u=np.asarray(list(U.values()));v=np.asarray(list(V.values()));data=[]
 for z in Q:
  if z['camera']!=name:continue
  X=np.asarray(z['endpointsXZ']);dv=X[1]-X[0];dv/=np.linalg.norm(dv);ax=int(np.argmin(abs(axes@dv)))
  if abs(axes[ax]@dv)>.12:continue
  # Three samples on each measured segment; group by candidate nearest
  # line index so duplicate Hough fragments cannot leak across split.
  x=X[0]+np.array([.15,.5,.85])[:,None]*(X[1]-X[0]);xyz=np.c_[x[:,0],gy(x[:,0],x[:,1]),x[:,1]];uv0=project(xyz,C,R,K,D,False);ci=int(np.rint((x.mean(0)@axes[ax])/pitch[ax]-phase[ax]));data.append((ax,ci,uv0,z['lengthM']))
 # Deduplicate line group contributions by equal total weight per group.
 groups={};S0={}
 for a,b,uv0,w in data:groups.setdefault((a,b),[]).append((uv0,w))
 for key,g in groups.items():
  if len(g)<1:continue
  g=sorted(g,key=lambda z:z[1],reverse=True)[:3];S0[key]=np.concatenate([z[0] for z in g])
 T=[z for z in sorted(S0) if (z[1]+z[0])%3!=0];H0=[z for z in sorted(S0) if z not in T]
 if len(T)<4 or len(H0)<2:continue
 # Optimize per-camera alignment under fixed globally chosen pitch and phase.
 def decode(a):return C+a[:3],Rotation.from_rotvec(a[3:]).as_matrix()@R
 def errs(a,keys):
  c,r=decode(a);return np.concatenate([residual(ground(S0[x],c,r,K)@axes[x[0]],x[0]) for x in keys])
 def cost(a):
  c,r=decode(a);f=project(A,c,r,K,D)-u;line=[]
  for x in T:
   e=errs(a,[x]);line.extend(e/.045/np.sqrt(len(e)))
  return np.r_[line,f.ravel()/3.,a[:3]/[.50,.18,.50],a[3:]/np.deg2rad(.75)]
 zero=np.zeros(6);lo=np.r_[[-.70,-.24,-.70],[-.032]*3];hi=-lo;best=None
 for off in ([0,0],[.25,0],[-.25,0],[0,.25],[0,-.25],[.25,.25],[-.25,-.25]):
  x=zero.copy();x[[0,2]]=np.asarray(off);f=least_squares(cost,x,bounds=(lo,hi),loss='soft_l1',f_scale=1.5,max_nfev=85)
  if best is None or f.cost<best.cost:best=f
 a=best.x;c,r=decode(a);e0=abs(errs(zero,H0));e1=abs(errs(a,H0));f0=np.linalg.norm(project(B0,C,R,K,D)-v,axis=1);f1=np.linalg.norm(project(B0,c,r,K,D)-v,axis=1);ctrl=np.linalg.norm(project(A,c,r,K,D)-u,axis=1);eye=c[1]-gy(c[0],c[2]);qual=bool(np.median(e1)<min(.095,np.median(e0)*.78) and np.median(f1)<max(5.,np.median(f0)*1.15) and np.median(ctrl)<5 and 1.<eye<2.15)
 selected=bool(qual and np.median(f1)<=np.median(f0)+1.0)
 row={'name':name,'trainingLineGroups':len(T),'reservedLineGroups':len(H0),'reservedJointBeforeM':float(np.median(e0)),'reservedJointAfterM':float(np.median(e1)),'reservedFixtureBeforePx768':float(np.median(f0)),'reservedFixtureAfterPx768':float(np.median(f1)),'fitFixtureMedianPx':float(np.median(ctrl)),'cameraCorrectionM':float(np.linalg.norm(a[:3])),'qualified':qual,'selectedConservative':selected};rows.append(row);print(row,flush=True)
 if selected:poses[name]=dict(q,C=c.tolist(),R=r.tolist(),jointPhasePoseQualified=True)
 im=Image.open(p/'images'/name).convert('RGB').resize((W,H));g=ImageDraw.Draw(im)
 for key in H0:
  uu=S0[key];g.line([tuple(uu[0]),tuple(uu[2])],fill='yellow',width=3)
 for a0,b0,b1 in zip(v,project(B0,C,R,K,D),project(B0,c,r,K,D)):
  g.line([tuple(a0),tuple(b0)],fill='orange',width=2);g.line([tuple(a0),tuple(b1)],fill='lime',width=2)
 im.thumbnail((512,384));x=kk%3*512;y=kk//3*415;proof.paste(im,(x,y));dr.text((x+3,y+388),f'{name} reserve grout {row["reservedJointBeforeM"]:.2f} to {row["reservedJointAfterM"]:.2f}m | {selected}',fill='white')
proof.save(o/'phase-pose-1384-private.jpg',quality=93);(o/'phase-pose-1384-public.json').write_text(json.dumps({'rows':rows,'qualifiedNewPoses':sum(q['qualified'] for q in rows),'selectedConservativePoses':sum(q['selectedConservative'] for q in rows),'limits':'Fixed train-derived lattice phase, refine TRAIN cameras from subset of line groups and fixture controls. Other line groups and named fixture points reserved. Not an independent appearance fit, nor proof of exact absolute slab placement.'},indent=2));(o/'phase-poses-1384-private.json').write_text(json.dumps({'poses':poses},indent=2))
