"""Selected visible upper stair nosings, no unknown lower flight/path."""
import numpy as np,json
from pathlib import Path
O=Path(__file__).resolve().parent;P=O.parent
r=json.load(open(O/'stair-fixed-axis-fit-private.json'));p=r['parametersFixedGuardAxis'];s,y,run,rise,t=p;prior=json.load(open(P/'signal-tower-landward-stair-prototype-1571/report.json'));origin=np.array(prior['frameOriginXYZ']);d=np.array([np.cos(t),0,np.sin(t)]);n=np.array([-np.sin(t),0,np.cos(t)])
# Clear width estimate ~3.22m uncertain on near side. Candidate conservative interior only.
lo=.20;hi=3.0;count=10
V=[];F=[];M=[];UV=[];up=np.array([0.,1.,0.])
materials=[{'name':'upper staircase dark gray stone tread; authored approximation','rgb':[.255,.26,.25],'roughness':.82},{'name':'lighter narrow observed nose-band appearance; material estimated','rgb':[.54,.55,.52],'roughness':.78},{'name':'shadowed stone riser','rgb':[.205,.21,.20],'roughness':.83}]
def q(a,b,Y):
 q=origin+d*a+n*b;q[1]=Y;return q
def quad(a,b,c,e,m,normal):
 a,b,c,e=map(np.asarray,[a,b,c,e])
 if np.dot(np.cross(b-a,c-a),normal)<0:b,e=e,b
 for v in [[a,b,c],[a,c,e]]:
  j=len(V);V.extend(v);F.append([j,j+1,j+2]);M.append(m);UV.append([[0,0],[1,0],[1,1]])
def tread(a,b,Y,m):
 quad(q(a,lo,Y),q(b,lo,Y),q(b,hi,Y),q(a,hi,Y),m,up)
def riser(a,Y0,Y1,m):
 quad(q(a,lo,Y0),q(a,hi,Y0),q(a,hi,Y1),q(a,lo,Y1),m,d)
# Each upper-flight nosing k indexes descending exposed upper-edge of vertical riser, observed 0..10.
# Build 10 intervals, treads after each upper nosing and stop exactly at last nosing, no unseen lower riser.
for k in range(count):
 a=s+run*k;b=a+run;Y0=y-rise*k;Y1=Y0-rise
 riser(a,Y1,Y0,2)
 tread(a,b-.024,Y1,0);tread(b-.024,b,Y1,1)
# Do not create bottom slab or unseen vertical closures through void.
# On top first observed line add a very narrow edge strip immediately preceding it only.
tread(s-.018,s,y,1)
V=np.array(V,'f4');F=np.array(F,'i4');M=np.array(M,'i2');UV=np.array(UV,'f4');ar=np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1)/2
assert np.isfinite(V).all() and (ar>1e-9).all()
np.savez_compressed(O/'upper-stair-visible-geometry-v1-private.npz',V=V,F=F,M=M,UV=UV)
# Geometric self-check: all new surfaces within source-constrained opening; near/south guard not crossed.
opening=np.array(prior['openingLocalS_T']);local=np.c_[(V-origin)@d,(V-origin)@n]
assert (local[:,0]>=0).all() and (local[:,0]<=opening[:,0].max()).all() and (local[:,1]>=.18).all() and (local[:,1]<=opening[:,1].max()).all()
# Actual treads connect via risers but not yet known safe route endpoints.
report={'format':'V=(X,Y,Z) local, Blender=(X,-Z,Y), F triangle indices, material M, per-corner UV. No photo atlas','materials':materials,'triangleCount':len(F),'stepNosingEvidenceCount':count+1,'constructedConsecutiveTreadIntervals':count,'firstNosingY':y,'lastNosingY':y-count*rise,'runM':run,'riseM':rise,'physicalLengthM':count*run,'interiorCandidateWidthM':hi-lo,'modelClearWidthEstimateM':r['estimatedClearWidthM'],'firstNosingEndXYZ':[q(s,lo,y).tolist(),q(s,hi,y).tolist()],'lastNosingEndXYZ':[q(s+count*run,lo,y-count*rise).tolist(),q(s+count*run,hi,y-count*rise).tolist()],'ridgeFitTrainingMedianPx':r['trainMedianLinePx'],'disjointRefinedFrame64MedianPx':r['appearanceReserve64MedianLinePx'],'wholeReserveTests':json.load(open(O/'stair-whole-validation-public.json')),'limits':'Only the directly observed upper sequence of 11 nosing ridges is reconstructed, constrained on prior guard axis. Width conservative interior based on source side picks; no claim of exact clear width. No unseen descent, intermediate landing, lower stair count, public route opening, connection to actual street or ferry. No collision proof against full scene. Source model top nosing Y differs prior curb-base Y by 0.114m; integrate only after actual same-camera inspection, not certify seamless landing. No backfilled stair solid or unverified walkway.'}
(O/'upper-stair-visible-geometry-v1-public.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items()if k not in ['materials','wholeReserveTests','limits']})
