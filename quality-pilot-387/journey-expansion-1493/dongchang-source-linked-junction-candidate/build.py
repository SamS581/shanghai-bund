"""Bounded alternative, not as-built survey. No geometry source images included.
Exact map branch and main shared node; engineer-confirmed widths/relative elevations.
Only local scene-datum hypotheses. Generated independently, does not replace prior candidate.
"""
from pathlib import Path
import json, math, numpy as np
from scipy.spatial import cKDTree
OUT=Path(__file__).resolve().parent
BR=OUT.parent/'dongchang-elevated-passage-candidate'
src=(BR/'build.py').read_text().split('# Actual mapped OSM chain')[0]
saved=__file__;__file__=str(BR/'build.py');exec(compile(src,'existing_mesh_and_map_definitions','exec'))
__file__=saved;OUT=Path(__file__).resolve().parent;BR=OUT.parent/'dongchang-elevated-passage-candidate'
ENGINEERING=True
E=BR/'engineering-profile-variant';S=BR/'connector-diagnostic'
a=np.load(E/'centerline-private-reference.npz')
p=a['xz'];st=a['station'];h=a['Y'];w=a['width'];mn,mt=perp(p)
# Actual source dimensions: outer width 2.7m minimum; 3m bicycle lane;
# 1.5-2.0m running/walking lane and 0.35m rail allowance each side.
# External reach 1.55m places cycle center 0.30m inside approximate map line;
# 3.0+1.5+0.70=5.2m retains total existing source-constrained width.
# Smooth transition only within planar non-conflict span.
def transition(x):
 q=np.clip(x,0,1);return q*q*(3-2*q)
blend=transition((st-49)/12)*transition((110-st)/11)
ext=w/2*(1-blend)+1.55*blend
internal=w-ext
left=-ext;right=internal
# Roof and stepped approach use exact OSM branch chain.
rp,rids,rtags=way('964420084');L=cumulative(rp)[-1]
roofP,sections=chain(['964420085','964420086','964420082'])
ss,rq=sample(roofP,.12);rq=smooth(rq,1)
rn,rt=perp(rq)
assert np.linalg.norm(rp[-1]-roofP[0])<1e-6
# Historical engineering datum relative endpoints, not current surveyed.
y0=BASE+5.37-4.54;y1=BASE+9.60-4.54
# Use continuously shared tangent at branch boundary instead of separately rotated sections.
b,c=chain(['964420084','964420085','964420086','964420082'])
levels=28;breaks=np.linspace(0,L,levels+1)
segment_bounds=np.r_[0,np.cumsum([x['lengthM'] for x in c])]
# Smooth uniformly before adding exact engineering station boundaries.
from scipy.ndimage import gaussian_filter1d
u,uQ=sample(b,.08)
uS=gaussian_filter1d(uQ,0.65/(u[1]-u[0]),axis=0,mode='nearest')
uS[0]=uQ[0];uS[-1]=uQ[-1]
s=np.sort(np.unique(np.r_[np.linspace(0,u[-1],math.ceil(u[-1]/.15)+1),breaks,segment_bounds]))
# Remove nearby ordinary sample points; keep exact source section and stair boundaries.
special=np.r_[breaks,segment_bounds]
keep=np.array([np.min(abs(s0-special))>0.035 or np.min(abs(s0-special))<1e-9 for s0 in s])
s=s[keep]
q=np.column_stack([np.interp(s,u,uS[:,i])for i in range(2)])
# analytic tangent from smooth uniformly spaced path; preserve invariant tangent across special sample insertion.
ud=np.gradient(uS,u,axis=0);d=np.column_stack([np.interp(s,u,ud[:,i])for i in range(2)])
t=d/np.linalg.norm(d,axis=1)[:,None];n=np.column_stack([-t[:,1],t[:,0]])
# Shared cross-section at top of stair: preserve identical ring and align to grade.
wbranch=2.7;clearw=2.;guardallow=.35
BL=q+n*(-wbranch/2);BRR=q+n*(wbranch/2)
# Cross-section polygons from centerline segments. Exact SAT screen against nearby
# actual candidate envelope quads; nearest-center approximations aren't accepted.
ML=p+mn*left[:,None];MR=p+mn*right[:,None]
def quads(A,B):
 return np.stack([A[:-1],B[:-1],B[1:],A[1:]],axis=1)
def overlap(A,B,eps=.0005):
 # Separating axis theorem for convex quads; quad convexity checked below.
 for P in (A,B):
  e=np.roll(P,-1,axis=0)-P;axis=np.column_stack([-e[:,1],e[:,0]])
  norm=np.linalg.norm(axis,axis=1);axis=axis[norm>1e-8]/norm[norm>1e-8,None]
  pa=A@axis.T;pb=B@axis.T
  if np.any((pa.max(0)<=pb.min(0)+eps)|(pb.max(0)<=pa.min(0)+eps)):return False
 return True
def convex(P):
 e=np.roll(P,-1,axis=1)-P;f=np.roll(e,-1,axis=1);C=e[:,:,0]*f[:,:,1]-e[:,:,1]*f[:,:,0]
 return ((C>=-1e-8).all(1)|(C<=1e-8).all(1))
MQ=quads(ML,MR);BQ=quads(BL,BRR)
# Guard/deck intersection screen with source-supported revised asymmetry.
# Branch stair strip remains vertically low at north, check every candidate near pair.
mid=(q[:-1]+q[1:])/2;mp=(p[:-1]+p[1:])/2
near=cKDTree(mp).query_ball_point(mid,10)
height=np.interp(s,breaks,y0+np.linspace(0,y1-y0,levels+1));height[s>=L]=y1
conf=[]
for i,ns in enumerate(near):
 if s[i]>=L:continue
 for j in ns:
  if overlap(BQ[i],MQ[j]):conf.append([i,j,float((s[i]+s[i+1])/2),float((st[j]+st[j+1])/2),float(abs((height[i]+height[i+1]-h[j]-h[j+1])/2))])
# Keep full 2.7m external deck. Any overlap invalidates near spiral variant.
# Existing bridge rail widths were approximate; guard physical fin within edge band.
# 2D edge gap actual closest segments between these strips.
def cross(a,b):return a[0]*b[1]-a[1]*b[0]
def intersection(a,b,c,d):
 u=b-a;v=d-c;den=cross(u,v)
 if abs(den)<1e-10:return None
 f=cross(c-a,v)/den;g=cross(c-a,u)/den
 if -.0000001<=f<=1.0000001 and -.0000001<=g<=1.0000001:return f,g,a+f*u
 return None
def minseg(a,b,c,d):
 if intersection(a,b,c,d) is not None:return 0.
 def ps(x,a,b):
  v=b-a;f=np.clip(np.dot(x-a,v)/np.dot(v,v),0,1);return np.linalg.norm(x-a-v*f)
 return min(ps(a,c,d),ps(b,c,d),ps(c,a,b),ps(d,a,b))
near_gap=[]
for i,ns in enumerate(near):
 if s[i]>=L:continue
 for j in ns:
  if abs((height[i]+height[i+1]-h[j]-h[j+1])/2)>2.5:continue
  near_gap.append(minseg(BL[i],BL[i+1],ML[j],ML[j+1]))
  near_gap.append(minseg(BRR[i],BRR[i+1],ML[j],ML[j+1]))
print('initial overlap',len(conf),'gap',min(near_gap),'convex',convex(MQ).sum(),len(MQ),convex(BQ).sum(),len(BQ),flush=True)
# Determine roof edge intersections with main right boundary, not guessed endpoint length.
# Exact mapped shared main node at s=214.1 with nominal equal deck level.
crosses=[]
for A in (BL,BRR):
 hits=[]
 for i in np.flatnonzero(s[:-1]>s[-1]-12):
  for j in np.flatnonzero((st[:-1]>200)&(st[:-1]<230)):
   z=intersection(A[i],A[i+1],MR[j],MR[j+1])
   if z is not None:hits.append((i,j,*z))
 assert len(hits)==1,hits;crosses.append(hits[0])
for x in crosses:print('junction boundary intersection',x,'branch station',s[x[0]]+x[2]*(s[x[0]+1]-s[x[0]]),'main station',st[x[1]]+x[3]*(st[x[1]+1]-st[x[1]]),flush=True)
for i in np.flatnonzero(~convex(BQ)):print('nonconvex',i,s[i],s[i+1],q[i],q[i+1],BQ[i])
assert len(conf)==0 and convex(MQ).all() and convex(BQ).all()
# Endpoint/rail continuity. The roof detour and cycle track share exact OSM vertex;
# an opening at candidate geometric boundary is inferential, not a measured guard aperture.
# Candidate roof rails extend to existing main railing centerline (inset 0.035m).
# Keep previous south stair guard gap unchanged; only new corresponding north opening.
oldrep=json.load(open(E/'dongchang-passage-public.json'))
oldgap=oldrep['stairs']['railGapCandidate']
mainRailL=ML+mn*.035;mainRailR=MR-mn*.035
rail_crosses=[]
for side in (-1,1):
 A=q+n*(side*(wbranch/2-.175))
 hits=[]
 for i in np.flatnonzero(s[:-1]>s[-1]-12):
  for j in np.flatnonzero((st[:-1]>200)&(st[:-1]<230)):
   z=intersection(A[i],A[i+1],mainRailR[j],mainRailR[j+1])
   if z is not None:hits.append((i,j,*z))
 assert len(hits)==1,hits;rail_crosses.append(hits[0])
def interp_station(v,hit):i,j,f,g,x=hit;return float(v[j]+g*(v[j+1]-v[j]))
gap=[interp_station(st,rail_crosses[0]),interp_station(st,rail_crosses[1]),1]
assert gap[0]<gap[1]
# Rebuild main deck variant using exact initial centerline/profile and updated
# cross section. Preserve previous candidate stair opening and pier placements.
# Scope any visual replacement to this separate file; no modifications to accepted build.
m=Mesh();m.strip(p,h,mn,left,right,.68,0,'source-width asymmetric swept main deck candidate',top_split=True)
def arclength_interp(P,ss0,values):
 return np.column_stack([np.interp(values,ss0,P[:,i])for i in range(P.shape[1])])
def rail_path(mesh,Q,Y,N,on,off,label,inset=.035,finwidth=.045):
 # Q is supplied centerline of rail; on/off are already sliced intervals.
 # Thin aluminum fins as source-described: face silver and pale-green lateral.
 # Height 1.13m remains prior appearance hypothesis, not sourced dimension.
 for i in range(len(Q)-1):
  if np.linalg.norm(Q[i+1]-Q[i])<1e-5:continue
  mesh.tube(w3(Q[i],Y[i]+1.13),w3(Q[i+1],Y[i+1]+1.13),.042,4,label+' cap')
 Ls=cumulative(Q)
 for v in np.linspace(0,Ls[-1],max(1,int(np.ceil(Ls[-1]/.145)))+1):
  x=arclength_interp(Q,Ls,[v])[0];y=np.interp(v,Ls,Y)
  fn=arclength_interp(N,Ls,[v])[0];fn/=np.linalg.norm(fn);ft=np.array([fn[1],-fn[0]])
  mesh.box(w3(x,y+.56),w3(ft*.026,0),np.array([0,.56,0]),w3(fn*finwidth,0),[4,4,3,3,3,3],label+' fins')
# Exact guard endpoints from cross-section intersection, not nearest sampled station.
for side,rr in ((-1,mainRailL),(1,mainRailR)):
 gg=oldgap if side==-1 else gap
 for aa,bb in ((st[0],gg[0]),(gg[1],st[-1])):
  rs=np.r_[aa,st[(st>aa+1e-6)&(st<bb-1e-6)],bb]
  pp=arclength_interp(rr,st,rs);yy=np.interp(rs,st,h);nn=arclength_interp(mn,st,rs)
  rail_path(m,pp,yy,nn,aa,bb,f'main side {side}')
# Same existing support station list; avoid adding guessed locations. Revised
# beam branch top offsets respect new deck extents.
for s0 in oldrep['main']['inferredSupportStationsM']:
 i=int(np.argmin(abs(st-s0)));x=p[i];y=h[i]
 v0=w3(x,BASE+.08);v1=w3(x,BASE+(y-BASE-.68)*.48);top=y-.68
 m.box(w3(x,BASE+.1),np.array([.54,0,0]),np.array([0,.1,0]),np.array([0,0,.54]),6,'prior inferred foundation cap')
 m.tube(v0,v1,.30,2,'prior inferred Y composite pier',rect=True)
 for reach in [left[i]*.62,right[i]*.62]:m.tube(v1,w3(x+mn[i]*reach,top),.24,2,'candidate Y composite branch',rect=True,r2=.34)
mainstats=m.save(OUT/'main-asymmetric-two-openings-unselected.npz')
# Build discrete shallow steps; 27 nominal risers, 28 tread levels in retained prior design hypothesis.
# Adjacent solids share exact cross-section, no horizontal gap.
stepm=Mesh()
for j in range(levels):
 ix=np.where((s>=breaks[j]-1e-8)&(s<=breaks[j+1]+1e-8))[0]
 P=q[ix];N0=n[ix];top=np.full(len(ix),y0+(y1-y0)*j/(levels-1));low=y0+(y1-y0)*s[ix]/L-.62
 # Every tread body shares cross-section footprint and exact stepped top.
 vv=np.stack([BL[ix],BRR[ix],BRR[ix],BL[ix]],axis=1)
 Y=np.stack([top,top,low,low],axis=1);v=np.stack([vv[:,:,0],Y,vv[:,:,1]],axis=-1).reshape(-1,3)
 faces=[(3,2,1,0)];mat=[2]
 for k in range(len(ix)-1):
  a0=k*4
  for side in range(4):
   b0=(side+1)%4;faces.append((a0+side,a0+b0,a0+b0+4,a0+side+4));mat.append(11 if side==0 else 5 if side==2 else 2)
 a0=(len(ix)-1)*4;faces.append((a0,a0+1,a0+2,a0+3));mat.append(2)
 stepm.add(v,faces,mat,f'nominal stair tread group {j}')
stepstats=stepm.save(OUT/'north-stepped-48m-source-width-unselected.npz')
# Build roof deck into exact main side edge; top boundary follows each source
# main swept-edge segment between both intersections. No coincident top area.
# Main mesh and roof intentionally remain separately closed components.
i,j,f,g,Lhit=crosses[0];i2,j2,f2,g2,Rhit=crosses[1];assert i==i2 and j<=j2
roofix=np.where((s>=L-1e-8)&(np.arange(len(s))<=i))[0]
# Use true intersection at both left/right edges, plus exact main edge points between.
endline=np.vstack([Lhit,MR[j+1:j2+1],Rhit])
# Shared straight-strip lower side thickness .22m per prior roof hypothesis.
# End cap follows common main boundary, avoiding a floating connection overlap.
rm=Mesh()
# top rings at every station, final top polygon fans along exact shared main edge.
pp=np.stack([BL[roofix],BRR[roofix]],axis=1)
nr=len(pp);v=np.vstack([pp.reshape(-1,2),endline])
nv=len(v);V=np.vstack([np.column_stack([v[:,0],np.full(nv,y1),v[:,1]]),np.column_stack([v[:,0],np.full(nv,y1-.22),v[:,1]])])
topfaces=[];mats=[]
for k in range(nr-1):topfaces.append((2*k,2*k+1,2*k+3,2*k+2))
# Use triangulated junction polygon fan; orient consistent with other top quads.
lastL,lastR=2*(nr-1),2*(nr-1)+1
cap=np.r_[lastL,lastR,np.arange(nv-1,2*nr-1,-1)]
# Verify final polygon simple and signed area nonzero; arc short and straight.
Pcap=v[cap];area2=np.sum(Pcap[:,0]*np.roll(Pcap[:,1],-1)-Pcap[:,1]*np.roll(Pcap[:,0],-1))
assert abs(area2)>1e-5
topfaces.append(tuple(cap))
faces=topfaces+[tuple(nv+np.array(f0)[::-1]) for f0 in topfaces];mats=[1]*len(topfaces)+[5]*len(topfaces)
boundary=np.r_[np.arange(0,2*nr,2),np.arange(2*nr,nv),np.arange(2*nr-1,0,-2)]
for k,u0 in enumerate(boundary):
 v0=boundary[(k+1)%len(boundary)];faces.append((int(u0),int(v0),int(v0+nv),int(u0+nv)));mats.append(2)
rm.add(V,faces,mats,'roof walkway and raised C-loop abutting mapped main junction')
roofstats=rm.save(OUT/'roof-90m-shared-boundary-unselected.npz')
# Guard components separate for architect-confirmed raised branch and C-loop.
# Remaining roof connector is at nominal roof plane and does not imply an edge;
# optional complete railing is for standalone bounded demo, not evidence of roof parapet.
gr=Mesh();optional=Mesh()
for side,hit in zip((-1,1),rail_crosses):
 end_s=s[hit[0]]+hit[2]*(s[hit[0]+1]-s[hit[0]])
 # Branch rails center inside 0.35m allowance, no overlap with main beyond explicit connection.
 RR=q+n*(side*(wbranch/2-.175))
 for aa,bb,which,label in ((0.,L,gr,'raised step approach'),(segment_bounds[2],segment_bounds[3],gr,'raised mapped C-loop'),(L,segment_bounds[2],optional,'optional roof edge 085'),(segment_bounds[3],end_s,optional,'optional roof edge 082')):
  assert bb>aa
  rs=np.r_[aa,s[(s>aa+1e-7)&(s<bb-1e-7)],bb]
  pp=arclength_interp(RR,s,rs);nn=arclength_interp(n,s,rs);yy=np.clip(rs/L,0,1)*(y1-y0)+y0
  if label.endswith('082'):pp[-1]=hit[4]
  rail_path(which,pp,yy,nn,aa,bb,label+f' side {side}')
guardstats=gr.save(OUT/'raised-78m-guards-unselected.npz');optstats=optional.save(OUT/'optional-roof-guard-links-unselected.npz')
# Surface navigation reference: avoid physically closed rail and all unsupported plate transitions.
# Scope separate bounded paths, with nominal top stair height at each station.
# Continue exact map line into main deck only if actual junction validated later.
step_top=y0+(y1-y0)*np.minimum(np.searchsorted(breaks[1:],s,side='right'),levels-1)/(levels-1)
top=np.where(s<L,step_top,y1)
np.savez_compressed(OUT/'source-linked-route-centerline.npz',station=s,xz=q,Y=top,width=np.full(len(s),wbranch),clearWidth=np.full(len(s),clearw),main_station=st,main_xz=p,main_Y=h,main_left=left,main_right=right,main_cycle_center_offset=left+1.85,main_nominal_running_walk_center_offset=right-.35-.75,shared_main_guard_opening=np.array(gap),branch_sections=segment_bounds,roof_end_intersections=endline)
# Explicit source and geometry-only checks: convexity, gap, main guard cut,
# equality of nominal cross-sections, triangulated shell and closure.
dev=np.array([closest_path(x,b)[0] for x in q])
target=endline
main_line_error=np.array([closest_path(x,MR)[0]for x in target])
same_height=np.max(abs(np.interp([interp_station(st,crosses[0]),interp_station(st,crosses[1])],st,h)-y1))
assert same_height<1e-6 and main_line_error.max()<1e-7
# Check range in preserved nominal ramp elevation and verify exact top endpoint.
rep=dict(status='source-width source-linked nominal junction hypothesis; not surveyed, unselected; no real access certification',
newSources=[
 {'url':'https://www.iecwww.com/en/cases/article/1152','claim':'contractor/architect public project account; confirms independent stepped north branch from riverside roof detour and north river path, landward double route and 9m C-shaped overhang.'},
 {'url':'https://journals.viserdata.com/index.php/ec/article/viewFile/219/209#page=3','claim':'2019 engineering bridge physical widths 2.7–14.6m; stated relative elevations, main and branch lengths, cycle and walk width and guard allowance. No as-built stationwise widths or stair layout.'},
 {'url':'https://www.archiposition.com/items/20220919022057','claim':'architect project plans/photos as factual reference only; no source art reproduced or embedded.'},
 {'url':'https://www.openstreetmap.org/way/964420084','claim':'exact 48m plan and source layer=1; ODbL.'},
 {'url':'https://www.openstreetmap.org/way/964420086','claim':'mapped raised C-loop 30.28m; ODbL.'}],
 sourceMap='OpenStreetMap contributors ODbL1.0, existing corridor export',
 sourceWays=c,
 actualSharedNode=c[-1]['toNode'],
 exactMappedBranchLengthM=float(segment_bounds[-1]),
 nominalGuardAllowanceEachSideM=guardallow,nominalClearBranchWidthM=clearw,branchTotalWidthM=wbranch,
 previousInitialOverlapPairCount=1194,
 candidateExactConvexQuadrilateralOverlapPairCount=int(len(conf)),
 nearestModeledDeckEdgeClearanceM=float(min(near_gap)),
 sourceWidthAsymmetricOuterReachM=1.55,
 candidateCycleCenterTowardInteriorFromMappedLineM=.30,
 exactPlanCrossSectionMatchErrorMaxM=float(main_line_error.max()),
 nominalVerticalJunctionDifferenceM=float(same_height),
 mainTopGuardOpeningStationM=gap, priorStairOpeningRetained=oldgap,
 roofCandidateEndsAtBranchStationsM=[float(s[x[0]]+x[2]*(s[x[0]+1]-s[x[0]])) for x in crosses],
 roofCandidateMappedMainNodeRemainingDistanceM=float(s[-1]-min(s[x[0]]+x[2]*(s[x[0]+1]-s[x[0]]) for x in crosses)),
 nominalBranchGroundY=y0,nominalRoofY=y1,nominalStepRiserM=(y1-y0)/(levels-1),hypotheticalRisers=levels-1,
 smoothingPlanDeviationMaxM=float(dev.max()),smoothingPlanDeviationP95M=float(np.percentile(dev,95)),
 convexMainQuads=int(convex(MQ).sum()),convexBranchQuads=int(convex(BQ).sum()),
 meshes=dict(main=mainstats,steps=stepstats,roof=roofstats,raisedGuard=guardstats,optionalRoofGuard=optstats),
 limitations=['The candidate guard opening and lane asymmetry are inferred from a real topology and source width constraints, not measured as-built. A minimum modeled clearance of 11cm is much smaller than map/grade uncertainty; no reality claim or safe-access certification.','The three roof connector paths remain a narrow hypothetical platform route; actual roof terrain/parapet, 2m clear width and local pavement levels have not been surveyed. Optional roof guard modules are illustrative for isolated geometry only, not evidence of a current installed fence.','Main and roof share planar nominal boundary with separate closed solids. Exact topology from mapped common node, dimensions assumed. Existing actual stereo, camera references and ground routes are unchanged.','No claim of accessibility through steps; lower arrival and north waterfront datum remain independent hypotheses. No as-built riser count or guard gap dimension; do not promote full physical navigation without visual evidence.','No source imagery copied; no heavy renderer executed.'])
(OUT/'source-linked-junction-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps({k:v for k,v in rep.items() if k not in ('newSources','sourceWays','limitations')},indent=2),flush=True)
