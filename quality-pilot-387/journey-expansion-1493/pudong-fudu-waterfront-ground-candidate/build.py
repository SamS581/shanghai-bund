"""Geographically bounded lower public Fudu riverfront platform candidate.
Source OSM paving-stone footways, water edge, exact asphalt plaza + parallel
asphalt cycleway. Flood-control official quoted Fudu lowest platform ~4.2m
relative design datum, NOT a grade survey. No new source pixels. Shoreline
sections separated wherever water geometry or mapped path jumps; uncertain
transition segments are NOT connected or promoted. NumPy only.
"""
from pathlib import Path
import numpy as np, math,json
ROOT=Path(__file__).resolve().parent;P=ROOT.parent;BR=P/'dongchang-elevated-passage-candidate'
src=(BR/'build.py').read_text().split('# Actual mapped OSM chain')[0]
saved=__file__;__file__=str(BR/'build.py');exec(compile(src,'bridge_map_mesh_defs','exec'));__file__=saved;ROOT=Path(__file__).resolve().parent;P=ROOT.parent
# Polygon triangulation from prior local standalone code; no build invoked.
code=(P/'dongchang-ocean-one-candidate/build.py').read_text().split('def area(p):',1)[1].split('# Box panels built',1)[0]
exec(compile('def area(p):'+code,'polygon_prism_defs','exec'))
MAT=[
 dict(name='dark gray stone paving joints',rgb=[.22,.225,.22],roughness=.95),
 dict(name='warm gray natural paver A',rgb=[.47,.47,.44],roughness=.83),
 dict(name='warm gray natural paver B',rgb=[.43,.445,.42],roughness=.86),
 dict(name='pale gray natural paver C',rgb=[.51,.50,.46],roughness=.86),
 dict(name='mid dark basalt-granite paver D',rgb=[.39,.40,.39],roughness=.86),
 dict(name='stone fascia dry gray',rgb=[.37,.385,.375],roughness=.84),
 dict(name='damp stone waterline gray brown',rgb=[.22,.25,.235],roughness=.85),
 dict(name='pale gray stone coping',rgb=[.51,.50,.46],roughness=.75),
 dict(name='cast-iron dark historical/modern uncertain rail',rgb=[.12,.145,.14],roughness=.38,metallic=.58),
 dict(name='weathered asphalt pedestrian plaza',rgb=[.255,.26,.255],roughness=.94),
 dict(name='weathered gray asphalt cycleway',rgb=[.22,.23,.225],roughness=.91),
 dict(name='grass park slope inferred',rgb=[.15,.24,.082],roughness=.93),
 dict(name='earth retaining fill',rgb=[.25,.21,.15],roughness=.95),
]
# Existing project shared datum, not surveyed.
city=json.load(open(P/'elevated-city-1506/city-mesh-1510-public.json'))
WATER=float(city['waterDatumY']);OFFSET=BASE-4.54
LOW=OFFSET+4.2;HIGH=OFFSET+6.9 # high floodwall datum only nearby source, not exact cycleway grade
raw,sec=chain(['964420092','964420083']) if False else (None,None)
# First way node order is north->south; reverse. Then reverse second to join.
p1,n1,t1=way('964420092');p2,n2,t2=way('964420083')
assert n1[0]==n2[-1]
raw=np.r_[p1[::-1],p2[-2::-1]];rs=cumulative(raw)
bank,bnid,bt=way('71118583');bs=cumulative(bank)
cy,cn,ct=way('495006336');cs=cumulative(cy)
pl,pnid,pt=way('964420093');pl=pl[:-1]
def at(s,p,t): return np.column_stack([np.interp(s,t,p[:,i])for i in [0,1]])
def proj(q,p,t):
 d=np.diff(p,axis=0);den=np.sum(d*d,axis=1);f=np.clip(np.sum((q-p[:-1])*d,axis=1)/np.maximum(den,1e-12),0,1);v=p[:-1]+d*f[:,None];dist=np.linalg.norm(v-q,axis=1);i=np.argmin(dist)
 return v[i],float(dist[i]),float(t[i]+f[i]*(t[i+1]-t[i])),int(i)
def inside(q,p):
 q=np.asarray(q);xx=p[:,0];zz=p[:,1];a=q[...,0,None];c=q[...,1,None]
 return (np.sum(((zz>c)!=(np.roll(zz,-1)>c))&(a<(np.roll(xx,-1)-xx)*(c-zz)/(np.roll(zz,-1)-zz+1e-17)+xx),axis=-1)%2).astype(bool)
# Check map-based plan geometry, then clip around jumps at pier inlets,
# around sharp switchback and toward unresolved lower-layer continuation.
# Each interval chosen after bank distance/monotonicity inspection.
intervals=[(18.,94.),(103.,162.),(179.,264.),(331.,376.)]
rng=np.random.default_rng(7331624)
deck=Mesh();stone=Mesh();wall=Mesh();rail=Mesh();reports=[]
all_masks=[];path_samples=[];all_s=[]
def shell(mesh,L,R,y0,y1,m,label,side=None):
 """Closed strip, one top/bottom per slice, arbitrary cross-section endpoints."""
 L,R=np.asarray(L,float),np.asarray(R,float);n=len(L)
 h0=np.broadcast_to(y0,n);h1=np.broadcast_to(y1,n)
 pts=np.stack([L,R,R,L],axis=1);H=np.stack([h1,h1,h0,h0],axis=1)
 v=np.stack([pts[:,:,0],H,pts[:,:,1]],axis=-1).reshape(-1,3)
 faces=[(3,2,1,0)];mats=[m if side is None else side]
 for i in range(n-1):
  k=i*4
  for j in range(4):
   jj=(j+1)%4;faces.append((k+j,k+jj,k+jj+4,k+j+4));mats.append(m if j==0 or side is None else side)
 k=(n-1)*4;faces.append((k,k+1,k+2,k+3));mats.append(m if side is None else side)
 mesh.add(v,faces,mats,label)
def slab(mesh,q0,q1,q2,q3,y,mat,label):
 p=np.array([q0,q1,q2,q3]);A=area(p)
 if abs(A)<1e-5:return False
 if A<0:p=p[::-1]
 # Tiny bevel for physically distinct joints. Base and upper inset quadrilaterals.
 c=p.mean(0);u=c+(p-c)*.986;vv=np.array([[x,h,z]for poly0,h in [(p,y-.045),(p,y-.012),(u,y)]for x,z in poly0])
 fs=[(0,1,2,3),(11,10,9,8)]
 for i in range(4):
  j=(i+1)%4;fs.extend([(i,i+4,j+4,j),(i+4,i+8,j+8,j+4)])
 mesh.add(vv,fs,mat,label);return True
for idx,(lo,hi) in enumerate(intervals):
 s=np.linspace(lo,hi,math.ceil((hi-lo)/.34)+1)
 q=at(s,raw,rs);q=smooth(q,1) # exact path endpoints
 meta=[proj(x,bank,bs)for x in q];b=np.array([x[0]for x in meta]);db=np.array([x[1]for x in meta]);bst=np.array([x[2]for x in meta])
 # Source path bank offset is measured from map, not arbitrary shore location.
 # Every selected section must remain monotone along exact water edge.
 assert np.all(np.diff(bst)<-.005),(idx,float(np.diff(bst).max()))
 assert db.min()>2.65 and db.max()<6.3,(idx,db.min(),db.max())
 inward=(q-b)/db[:,None];L=b+.08*inward;R=q+1.65*inward;W=np.linalg.norm(R-L,axis=1)
 # Audit center and both lateral sampled rails for land (water polygon excludes land).
 assert not inside(q,bank).any(),('mapped path on water',idx)
 assert not inside(R,bank).any(),('platform inland edge on water',idx)
 assert not inside(L+.015*inward,bank).any(),('waterward paving exceeds mapped bank',idx)
 # Base slab follows accurate bank-side strip. Excludes map's ambiguous inlet spans.
 shell(deck,L,R,LOW-.19,LOW-.045,0,f'Fudu lower platform {idx+1} stone joint substrate',5)
 all_masks.append(np.r_[L,R[::-1]].tolist())
 # Natural paving style supported by OSM and original project developer.
 # Joint spacing/stone rhythm inferred; small closed stone components at nominal
 # 0.62 x 0.42m with restrained color variation. No false source texture.
 # Row edges follow the curved strip, widths vary with actual bank/path offset.
 rowlen=.62;st=np.linspace(lo,hi,math.ceil((hi-lo)/rowlen)+1);nrows=len(st)-1
 def lr(t):return at(t,L,s),at(t,R,s)
 ns=max(5,math.ceil(np.median(W)/.42));pieces=0
 for j in range(nrows):
  start=st[j]+.003;end=st[j+1]-.003;l,rr=lr([start,end])
  # Stagger every other longitudinal row.
  edges=np.r_[0.,(np.arange(1,ns)+(.5 if j%2 else 0))/ns,1.]
  for v0,v1 in zip(edges[:-1],edges[1:]):
   delta=.003/max(np.linalg.norm(rr[0]-l[0]),.01)
   if v1-v0<2*delta:continue
   f0=v0+delta;f1=v1-delta
   p0=l[0]+f0*(rr[0]-l[0]);p1=l[1]+f0*(rr[1]-l[1]);p2=l[1]+f1*(rr[1]-l[1]);p3=l[0]+f1*(rr[0]-l[0])
   if slab(stone,p0,p1,p2,p3,LOW,int(rng.choice([1,2,3,4],p=[.47,.27,.19,.07])),f'paver section {idx+1} row {j}'):pieces+=1
 # Actual mapped water edge, strong plan constraint, inferred vertical wall face.
 # Clip exact source bank polyline between matched endpoints, explicitly include
 # every mapped vertex internal to the range (do not smooth shoreline).
 bstation=np.sort(np.unique(np.r_[np.linspace(bst[-1],bst[0],math.ceil((bst[0]-bst[-1])/.5)+1),bs[(bs>bst[-1])&(bs<bst[0])]]))[::-1]
 bb=at(bstation,bank,bs);ip=np.argmin(np.linalg.norm(bb[:,None]-b[None,:,:],axis=-1),axis=1);n0=inward[ip]
 insideWall=bb+.32*n0
 shell(wall,bb,insideWall,WATER-.75,LOW-.55,6,f'Fudu mapped wet bank lower wall {idx+1}',6)
 shell(wall,bb,insideWall,LOW-.55,LOW-.10,5,f'Fudu mapped dry wall {idx+1}',5)
 shell(wall,bb+.01*n0,bb+.43*n0,LOW-.10,LOW+.035,7,f'Fudu coping {idx+1}',5)
 # Optional candidate guard only: historical developer cast iron, current exact
 # rail pattern unknown. 1.1m nominal code height, no claim of as-built safety.
 # Railing independent from platform and wall so updated later independently.
 rline=bb+.22*n0
 for j in range(len(rline)-1):
  A=rline[j];B=rline[j+1]
  if np.linalg.norm(B-A)<1e-5:continue
  for hh,rrad in [(1.1,.037),(.14,.022)]:
   rail.tube(w3(A,LOW+hh),w3(B,LOW+hh),rrad,8,f'optional cast iron rail {idx+1}')
 ls=cumulative(rline);ts=np.arange(0,ls[-1]-1e-8,.145);xp=at(ts,rline,ls)
 for j,P0 in enumerate(xp):
  if j%10==0:
   rail.tube(w3(P0,LOW+.03),w3(P0,LOW+1.1),.045,8,f'optional iron post {idx+1}',rect=True)
  else:
   rail.tube(w3(P0,LOW+.105),w3(P0,LOW+1.08),.015,8,f'optional iron baluster {idx+1}',rect=True)
 # Path-floor mesh validation samples centered and ±.65m across path direction.
 T=np.arange(lo+.04,hi-.04,.34);Q=at(T,q,s);NN=at(T,inward,s)
 path_samples.append(np.concatenate([Q-.65*NN,Q,Q+.65*NN],axis=0));all_s.append(T)
 reports.append(dict(segment=idx+1,mappedStationRangeM=[lo,hi],supportedLengthM=hi-lo,actualBankRangeSourceStationM=[float(bst[-1]),float(bst[0])],centerBankDistanceRangeM=[float(db.min()),float(db.max())],candidatePlatformWidthRangeM=[float(W.min()),float(W.max())],paverCount=pieces,clearanceToRiverMinM=float(db.min()),assumedSceneTopY=LOW,waterDatumY=WATER,waterToCandidateTopM=LOW-WATER,clipLegacyTerrainPolygonXZ=all_masks[-1],footwayCenterlineXZ=q.tolist()))
# Exact mapped pedestrian asphalt area; separate because actual grade unspecified.
# It lies adjacent to known lower platform. Candidate constant LOWER datum as
# a hypothesis (not surveyed); full polygon exact rather than arbitrary rectangle.
plm=Mesh();prism(plm,pl,LOW-.16,LOW-.045,9,9,'mapped asphalt pedestrian plaza 964420093')
plstats=plm.save(ROOT/'mapped-asphalt-plaza-level-hypothesis.npz')
# Parallel cycleway exact horizontal OSM line only, nominal high-side datum
# is a terrain hypothesis, not evidence the mapped cycleway is at 6.9m.
# Clip to nearest corresponding waterfront stretch, exclude descending far ends.
cycle_st=np.arange(1.,cs[-1]-1.0,.6);cp=at(cycle_st,cy,cs);cp=smooth(cp,2);cn0,_=perp(cp)
cyclem=Mesh();shell(cyclem,cp-cn0*1.5,cp+cn0*1.5,HIGH-.14,HIGH-.015,10,'mapped asphalt cycleway nominal upper level',12)
cystats=cyclem.save(ROOT/'mapped-cycleway-upper-level-hypothesis.npz')
stats=dict(deck=deck.save(ROOT/'lower-platform-substrate.npz'),paving=stone.save(ROOT/'lower-platform-stone-pavers.npz'),seawall=wall.save(ROOT/'lower-platform-mapped-seawall.npz'),optionalRailing=rail.save(ROOT/'lower-platform-historical-style-rail-unselected.npz'))
np.savez_compressed(ROOT/'lower-platform-navigation-samples.npz',samplesXZ=np.concatenate(path_samples),candidateY=LOW,sourceRouteStation=rs,sourceRouteXZ=raw,intervals=np.array(intervals))
# Source audit: station intervals intentionally leave unverified lower/elevated
# transitions; 420m route map isn't equivalent to 420m confirmed 3D route.
report=dict(status='unselected source-datum lower waterfront candidate; disconnected physical platforms only, no claim of continuous walk',
 originWGS84=O,materials=MAT,meshes=stats,asphaltPlaza=dict(osmWay='964420093',surface='asphalt',mappedPolygonXZ=pl.tolist(),mappedAreaM2=abs(area(pl)),candidateDatumY=LOW-.045,mesh=plstats,gradeConfidence='unverified; lower platform adjacency only; no selection'),
 parallelCycleway=dict(osmWay='495006336',surface='asphalt',mappedLengthM=float(cs[-1]),renderedCandidateLengthM=float(cycle_st[-1]-cycle_st[0]),widthMAssumed=3.,candidateDatumY=HIGH-.015,mesh=cystats,gradeConfidence='unverified absolute cycleway grade. Nearby documented top flood wall 6.9m and historian sloped greenbelt support high-side hypothesis only.'),
 exactMappedWalkLengthM=float(rs[-1]),mappedWays=['964420092','964420083'],sourceSupportedHorizontalPlanM=sum(b-a for a,b in intervals),disconnectedIntervals=reports,unmodeledTransitionM=float(rs[-1]-sum(b-a for a,b in intervals)),
 sourceDatums=dict(fuduLowestPlatformReportedM=4.2,publishedNorthStairStartM=5.37,publishedNorthStairRoofM=9.60,nearbyFloodWallM=6.90,adoptedDatumTransform=OFFSET,candidateLowestPlatformY=LOW,candidateUpperY=HIGH,waterY=WATER,limitations='The Fudu 4.2m report applies to lowest point somewhere in Fudu World section, not all sampled shoreline; candidate uniform level is intentionally not surveyed. Both transitions to stair and lower layer path unknown; no physical route join.'),
 sources=[
 {'url':'https://www.thepaper.cn/newsDetail_forward_24477026','claim':'quoting municipal flood control and expert: lowest Fudu World waterfront point ~4.2m, high tide can cover it; no exact station in article'},
 {'url':'https://www.shobserver.cn/wxShare/html/234012.htm','claim':'first-person developer account: southern demonstration 1km from Dongchang to Lujiazui, avg50–80m wide, cast-iron rail and natural paving stones; historic original construction, not exact current design'},
 {'url':'https://k.sina.cn/article_5044281310_12ca99fde020018oa4.html','claim':'first-person planner: using sloping greenbelt to conceal 7m flood wall'},
 {'url':'https://www.thepaper.cn/newsDetail_forward_24521968?commTag=true','claim':'design professor describes Dongchang greenbelt hard waterside plaza, raised landscaped floodwall, path levels; not exact station survey'},
 {'url':'https://www.shobserver.cn/sgh/detail?id=1646298','claim':'2025 water science source states 6.9m main floodwall behind Pudong Art Museum farther north; does not establish local cycleway grade'},
 {'url':'https://swj.sh.gov.cn/cmsres/c0/c0fa0b0be6894b16806170ab4ce2870a/657ed5ea956143eb07c43219159dc0f8.pdf#page=108','claim':'2025 Shanghai flood-wall design standard min 1.1m public waterside rail, not proof as built'},
 {'url':'https://www.openstreetmap.org/way/964420092','license':'ODbL1.0, © OpenStreetMap contributors','claim':'mapped paved-stone footway exact plan'},
 {'url':'https://www.openstreetmap.org/way/964420083','license':'ODbL1.0, © OpenStreetMap contributors','claim':'mapped paved-stone footway exact plan'},
 {'url':'https://www.openstreetmap.org/way/964420093','license':'ODbL1.0, © OpenStreetMap contributors','claim':'mapped pedestrian asphalt area exact polygon'},
 {'url':'https://www.openstreetmap.org/way/495006336','license':'ODbL1.0, © OpenStreetMap contributors','claim':'mapped asphalt cycleway exact plan'},
 {'url':'https://www.openstreetmap.org/way/71118583','license':'ODbL1.0, © OpenStreetMap contributors','claim':'mapped Huangpu river boundary exact source plan'}
 ],
 limitations=['No photogrammetric ground reconstruction. Stone dimensions, color variations, nominal level, wall profile, rail design all physical estimates; not current as-built scan.','Source lowest Fudu level is localized and cannot certify full route datum; candidate deliberately disconnected at bank inlets, stair/roof exit and lower-layer transition.','Existing generic terrain is higher than candidate deck (scene Y -3.43 vs -3.77); clip precise substrate masks first before actual render. Avoid deleting private context or changing global land.','No new private source publication, no actual renderer validation, no shared scene edits.'])
(ROOT/'fudu-waterfront-ground-public.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k in ['status','meshes','sourceSupportedHorizontalPlanM','unmodeledTransitionM','sourceDatums','asphaltPlaza','parallelCycleway']},indent=2))
