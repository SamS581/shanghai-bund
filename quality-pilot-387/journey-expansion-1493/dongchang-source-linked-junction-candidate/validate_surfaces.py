"""Independent actual triangle-level geometry tests. Does not certify actual Shanghai grades/access."""
from pathlib import Path
import numpy as np,json
from scipy.spatial import cKDTree
D=Path(__file__).resolve().parent
a=np.load(D/'source-linked-route-centerline.npz')
b=np.load(D/'lower-18m-datum-transition-centerline.npz')
report=json.load(open(D/'source-linked-junction-public.json'))
low=json.load(open(D/'lower-18m-datum-transition-public.json'))
def uvinterp(P,s,t):return np.column_stack([np.interp(t,s,P[:,i])for i in range(P.shape[1])])
def normals(P):
 x=np.gradient(P,axis=0);x/=np.linalg.norm(x,axis=1)[:,None];return np.column_stack([-x[:,1],x[:,0]])
def mesh(path,mats):
 z=np.load(D/path);v=z['vertices'].astype(float);f=z['triangles'];m=z['material_ids'];t=v[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);lenN=np.linalg.norm(n,axis=1)
 keep=np.isin(m,mats)&(n[:,1]/lenN>.7)
 P=t[keep];return P
step=mesh('north-stepped-48m-source-width-unselected.npz',[11])
roof=mesh('roof-90m-shared-boundary-unselected.npz',[1])
main=mesh('main-asymmetric-two-openings-unselected.npz',[0,1,7])
lower=mesh('lower-18m-datum-transition-unselected.npz',[1])
# Actual independent triangle ray tests, not centerline extent check.
def rays(T,X,Y,tolerance=.012):
 P=T[:,:,(0,2)];V=T[:,:,1];C=P.mean(1);radius=np.linalg.norm(P-C[:,None,:],axis=-1).max()
 tree=cKDTree(C);near=tree.query_ball_point(X,radius+1e-5);actual=[]
 for x,y,ns in zip(X,Y,near):
  if not ns:actual.append(None);continue
  p=P[ns];v=V[ns];aa=p[:,1]-p[:,0];bb=p[:,2]-p[:,0];f=x-p[:,0]
  den=aa[:,0]*bb[:,1]-aa[:,1]*bb[:,0];k=(f[:,0]*bb[:,1]-f[:,1]*bb[:,0])/den;l=(aa[:,0]*f[:,1]-aa[:,1]*f[:,0])/den
  inside=(k>=-2e-4)&(l>=-2e-4)&(k+l<=1+2e-4)
  if not inside.any():actual.append(None);continue
  yy=v[:,0]+k*(v[:,1]-v[:,0])+l*(v[:,2]-v[:,0]);yy=yy[inside];actual.append(float(yy[np.argmin(np.abs(yy-y))]))
 e=np.array([np.nan if x is None else x-y for x,y in zip(actual,Y)])
 return dict(samples=len(X),supported=int(np.isfinite(e).sum()),withinTolerance=int((np.abs(e)<=tolerance).sum()),errorMaxM=float(np.nanmax(abs(e))),toleranceM=tolerance,missingIndexes=np.flatnonzero(~np.isfinite(e)).tolist(),outlierIndexes=np.flatnonzero(np.isfinite(e)&(abs(e)>tolerance)).tolist())
def samples_line(p,s,t,h,lateral=.85):
 q=uvinterp(p,s,t);nn=normals(q);yy=np.interp(t,s,h)
 return np.vstack([q+lateral*nn,q,q-lateral*nn]),np.tile(yy,3)
s=a['station'];p=a['xz'];Y=a['Y'];L=float(a['branch_sections'][1]);riser=report['nominalStepRiserM']
# Use individual treads only; avoid exact shared riser edge where two tops coexist.
breaks=np.linspace(0,L,report['hypotheticalRisers']+2)
ts=np.arange(.03,L-.03,.10);ts=ts[np.min(abs(ts[:,None]-breaks),axis=1)>.025]
X=uvinterp(p,s,ts);N=normals(X);y=report['nominalBranchGroundY']+riser*np.searchsorted(breaks[1:],ts,side='right');xs=np.vstack([X-.85*N,X,X+.85*N]);ys=np.tile(y,3)
checks={'steps':rays(step,xs,ys)}
# Actual roof route continues all the way through the join into main nominal surface.
tt=np.arange(L+.02,s[-1]-.015,.08);X,Y0=samples_line(p,s,tt,Y,.85)
checks['roof_onto_main']=rays(np.r_[roof,main],X,Y0)
# Narrow high-value junction strip: ±0.80m path offsets, exact main same top.
tt=np.arange(s[-1]-7,s[-1]-.015,.025);X,Y0=samples_line(p,s,tt,Y,.80)
checks['junction_7m']=rays(np.r_[roof,main],X,Y0)
# Crossing from lower 18m to step at actual shared start. Exclude tiny shared
# endpoint tolerance for exact line sampling and compare each surface separately.
ls=b['station'];lp=b['xz'];ly=b['Y'];tt=np.arange(.025,ls[-1]-.025,.08);X,Y0=samples_line(lp,ls,tt,ly,.85)
checks['lower18']=rays(lower,X,Y0,.012)
# Main route st214..316 is exact mapped passage; test nominated walking lane
# (source width1.5–2m hypothesis) on inside edge each direction.
ms=a['main_station'];mp=a['main_xz'];my=a['main_Y'];left=a['main_left'];right=a['main_right'];tt=np.arange(214.15,315.9,.10);C=uvinterp(mp,ms,tt);N=normals(C);Y0=np.interp(tt,ms,my)
# Center on nominal inward-right running/walking region, at 1.0m inside right edge.
rr=np.interp(tt,ms,right)-1.10;Q=C+N*rr[:,None]
checks['actual_mapped_main_101m']=rays(main,np.vstack([Q-.55*N,Q,Q+.55*N]),np.tile(Y0,3),.025)
# Surface clearance along 48m approach: no rail within 0.85m center corridor.
# Guard meshes cap and vertical fin geometry actual exported vertices; check
# point-to-centerline nearest segment for guard parts in local same-height span.
g=np.load(D/'raised-78m-guards-unselected.npz');gv=g['vertices'].astype(float)
# Distances to branch centerline using nearest segment in local KD radius;
# vertices only (not true swept body collision), report as additional diagnostic.
q=gv[:,[0,2]];mid=(p[:-1]+p[1:])/2;T=cKDTree(mid);near=T.query(q,k=4)[1];A=p[near];U=p[near+1]-A;f=np.clip(np.sum((q[:,None]-A)*U,axis=2)/np.sum(U*U,axis=2),0.,1.);D0=np.linalg.norm(q[:,None]-A-U*f[:,:,None],axis=2)
nearest=float(D0.min());checks['raisedGuardVertexNearestCenterlineM']=nearest
# Actual seam from previous platform pavers to new land: prior deck and paver
# supports may have grout at Y-.045; check continuity only by geometry tolerance.
F=D.parent/'pudong-fudu-waterfront-ground-candidate';z=np.load(F/'lower-platform-substrate.npz');v=z['vertices'];f=z['triangles'];m=z['material_ids'];T=v[f];norm=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]);eps=np.linalg.norm(norm,axis=1);prev=T[(norm[:,1]/eps)>.7].astype(float)
# Check a 3m walk across the new seam and onto prior first platform centerline.
j=np.load(F/'lower-platform-navigation-samples.npz');rr=j['sourceRouteXZ'];rs=j['sourceRouteStation']
tt0=np.arange(ls[-1]-1.5,ls[-1]-.02,.1);xx,yy=samples_line(lp,ls,tt0,ly,.7)
tt1=np.arange(ls[-1]+.03,ls[-1]+1.5,.1);qq=uvinterp(rr,rs,tt1);nn=normals(qq);zz=np.vstack([qq+nn*.7,qq,qq-nn*.7]);y1=np.full(len(zz),float(j['candidateY'])-.045)
checks['lower_seam_approach']=rays(lower,xx,yy)
checks['prior_platform_after_seam']=rays(prev,zz,y1,.012)
out=dict(status='geometry-only ray tests; modeled grade, route access and scene clipping unknown',checks=checks,notes=['Rays test real NPZ triangles, not only centerline correspondence.', 'No renderer or scene collision test beyond local geometry; rail junction widths and nominal elevation fit remain hypotheses.', 'Guard clearance measured as sampled exported vertex distance; actual continuous collision not certified.'])
(D/'source-linked-surface-validation-public.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
