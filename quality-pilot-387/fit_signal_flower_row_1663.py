"""Source-visible curbside vessel row line; exact individual correspondence
not asserted. Ground height constrained by prior nearby physical row.
Observed base picks in separate camera views and leave-view evaluation."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
p=Path(__file__).resolve().parent;J=p/'journey-expansion-1493';O=J/'signal-flower-row-extended-1663';M=json.load(open(O/'road-row-cameras-private.json'));A=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=A['C'];obs={
64:[[76,466],[173,448],[255,436],[399,412],[453,404],[515,395],[687,369]],
65:[[216,450],[292,438],[451,409],[526,395],[576,387]],
68:[[73,514],[235,466],[300,453],[355,439]],
66:[[45,478],[120,466],[209,445],[275,433]], # approximate visible row bases; independent geometric check
}
def unit(q):return q/max(1e-8,np.linalg.norm(q))
def basis(i):
 t=np.array(M[str(i)]['target']);f=unit(t-C[i]);r=unit(np.cross(f,[0,1,0]));u=np.cross(r,f);return f,r,u,M[str(i)]['focal']
def ray(i,a):
 f,r,u,F=basis(i);x,y=a;return unit(f+(x+.5-540)/F*r+(360-y-.5)/F*u)
def unproj(i,p,Y):
 d=ray(i,p);return C[i]+(Y-C[i,1])/d[1]*d
def proj(i,q):
 f,r,u,F=basis(i);d=q-C[i];return np.stack([F*(d@r)/(d@f)+539.5,359.5-F*(d@u)/(d@f)],-1)
train=[64,65,68];reserve=[66];Y=-5.79;pp=np.array([unproj(i,z,Y)[[0,2]]for i in train for z in obs[i]]);c0=np.median(pp,0);_,_,v=np.linalg.svd(pp-c0);u0=v[0];u0*=1 if u0[1]>0 else -1
theta=np.arctan2(u0[1],u0[0]);ref=c0
def line(q):
 t,ofs,Y=q;d=np.array([np.cos(t),np.sin(t)]);n=np.array([-d[1],d[0]]);c=ref+ofs*n;return c,d,Y
def errs(q,ids):
 c,d,Y=line(q);P=np.array([[*(c-35*d),Y],[*(c+35*d),Y]])[:,[0,2,1]];out=[]
 for i in ids:
  a,b=proj(i,P);n=unit(np.array([-(b-a)[1],(b-a)[0]]));out.extend((np.array(obs[i])-a)@n)
 return np.array(out)
r=least_squares(lambda q:np.r_[errs(q,train),.4*(q[2]+5.79)], [theta,0,Y],bounds=([theta-.25,-1.5,-6.15],[theta+.25,1.5,-5.4]),loss='soft_l1',f_scale=5,max_nfev=75);c,d,Y=line(r.x);s=[float((unproj(i,z,Y)[[0,2]]-c)@d)for i in train for z in obs[i]]
# Individual distances within each photo reveal repeating spacing; gaps are
# occlusion omissions. Keep the robust lower half of observed separations.
gaps=[]
for i in train:
 a=np.sort([(unproj(i,z,Y)[[0,2]]-c)@d for z in obs[i]]);gaps.extend(np.diff(a).tolist())
gaps=np.array(gaps);good=gaps[(gaps>.8)&(gaps<3.3)];spacing=float(np.median(good));spacing=np.clip(spacing,1.35,2.5)
# Span only the interval directly supported by the visible row; phase not
# a correspondence fit, all repeating vessels remain illustrative.
offsets=np.arange(min(s)+.2,max(s)-.15,spacing);centers=[(c+t*d).tolist()for t in offsets];rep={'trainCameraIndices':train,'reserveGeometricCameraIndices':reserve,'medianTrainImageLineErrorPx':float(np.median(abs(errs(r.x,train)))),'medianSeparateImageLineErrorPx':float(np.median(abs(errs(r.x,reserve)))),'candidateBaseY':float(Y),'lineOriginXZ':c.tolist(),'directionXZ':d.tolist(),'directlyVisibleSpanM':float(max(s)-min(s)),'approxSpacingM':float(spacing),'observedAdjacentGapsM':gaps.tolist(),'candidateCentersXZ':centers,'limits':'Visible planter bases manually picked; camera ray line fit with prior ground height bounded, not exact individual correspondence or current count. Repeating shell and flower geometry authored from earlier source-linked row, inferred individual spacing/height and anchor. Reserve66 approximate line only, no whole-photo holdout or certified walk route.'}
(O/'curbside-row-fit-public.json').write_text(json.dumps(rep,indent=2));(O/'curbside-row-observations-private.json').write_text(json.dumps(obs,indent=2));print({k:v for k,v in rep.items()if k not in ('candidateCentersXZ','observedAdjacentGapsM')});print('centers',len(centers),'span',centers[:1],centers[-1:])
