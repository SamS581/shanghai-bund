"""Physical, explicitly provisional Dongchang elevated passage from OSM mapped paths.
Sources: actual engineering drawings/dimensions, license-free factual constraints,
and ODbL mapped paths; no proprietary image or texture embedded.
Run from any cwd with numpy. Output closed component meshes; X east,Y up,Z south.
"""
from pathlib import Path
import json, math, sys, xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parent; P=ROOT.parent
ENGINEERING="--engineering-profile" in sys.argv
D=ROOT/("engineering-profile-variant" if ENGINEERING else "");D.mkdir(exist_ok=True)
O=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84']
S=np.array([O['metersPerDegLon'],-O['metersPerDegLat']]); OR=np.array([O['lon'],O['lat']])
R=ET.parse(P/'map/journey-corridor.osm').getroot()
N={n.get('id'):(np.array([float(n.get('lon')),float(n.get('lat'))])-OR)*S for n in R.findall('node')}
BASE=float(json.load(open(P/'elevated-city-1506/city-mesh-1510-public.json'))['groundDatumY'])
def way(wid):
 w=R.find("way[@id='%s']"%wid)
 assert w is not None,wid
 return np.array([N[q.get('ref')] for q in w.findall('nd')]),[q.get('ref') for q in w.findall('nd')],{q.get('k'):q.get('v') for q in w.findall('tag')}
def cumulative(p): return np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
def chain(ids):
 points=[]; prev=None; sections=[]
 for wid in ids:
  q,n,t=way(wid)
  if prev and n[0]!=prev:
   assert n[-1]==prev,(wid,n[0],n[-1],prev)
   q=q[::-1];n=n[::-1]
  sections.append(dict(way=wid,lengthM=float(cumulative(q)[-1]),fromNode=n[0],toNode=n[-1],tags=t))
  points.extend(q if prev is None else q[1:]);prev=n[-1]
 return np.array(points),sections
def sample(p,spacing=.7,insert=()):
 s=cumulative(p);t=np.sort(np.unique(np.r_[np.linspace(0,s[-1],math.ceil(s[-1]/spacing)+1), np.asarray(insert)]))
 return t,np.column_stack([np.interp(t,s,p[:,i]) for i in (0,1)])
def smooth(p,n=3):
 q=p.copy()
 for _ in range(n):
  q[1:-1]=.25*q[:-2]+.5*q[1:-1]+.25*q[2:]
 return q
def perp(p):
 d=np.gradient(p,axis=0); unit=d/np.maximum(np.linalg.norm(d,axis=1)[:,None],1e-9)
 return np.column_stack([-unit[:,1],unit[:,0]]),unit
def profile(t,knots):
 return np.interp(t,[k[0] for k in knots],[k[1] for k in knots])
def w3(xz,y):return np.array([xz[0],y,xz[1]],float)
def closest_path(q,p,t=None):
 seg=np.diff(p,axis=0); den=np.sum(seg**2,axis=1)
 f=np.clip(np.sum((q-p[:-1])*seg,axis=1)/np.maximum(den,1e-12),0,1)
 pp=p[:-1]+f[:,None]*seg; d=np.linalg.norm(pp-q,axis=1);i=int(np.argmin(d))
 return float(d[i]),i,float(f[i]),(float(t[i]+f[i]*(t[i+1]-t[i])) if t is not None else None)
MAT=[
 dict(name='physical muted oxide-red cycle wearing surface',rgb=[.26,.095,.069],roughness=.87),
 dict(name='warm gray paving',rgb=[.49,.48,.44],roughness=.89),
 dict(name='silver-gray steel box fascia',rgb=[.52,.54,.54],roughness=.42,metallic=.55),
 dict(name='pale green fin face',rgb=[.59,.68,.42],roughness=.48,metallic=.23),
 dict(name='silver-gray rectangular tube edge',rgb=[.68,.68,.63],roughness=.41,metallic=.50),
 dict(name='dark gray underside steel',rgb=[.28,.29,.28],roughness=.47,metallic=.40),
 dict(name='inferred light concrete pier footing',rgb=[.51,.51,.48],roughness=.79),
 dict(name='dark muted deck drainage/coping',rgb=[.27,.29,.27],roughness=.72),
 dict(name='dark warm wood seat',rgb=[.25,.102,.055],roughness=.62),
 dict(name='planter greenery',rgb=[.10,.19,.052],roughness=.96),
 dict(name='inferred brushed steel stair rail',rgb=[.44,.44,.42],roughness=.33,metallic=.65),
 dict(name='inferred stair stone/concrete tread',rgb=[.49,.46,.42],roughness=.83)]
class Mesh:
 def __init__(self):self.V=[]; self.F=[]; self.M=[]; self.parts=[]
 def add(self,vertices,faces,material,label):
  v=np.asarray(vertices,float); fs=[]; ms=[]
  for i,face in enumerate(faces):
   for j in range(1,len(face)-1):
    fs.append((face[0],face[j],face[j+1])); ms.append(material if isinstance(material,int) else material[i])
  f=np.asarray(fs,dtype=np.int32)
  # Closed-component winding and positive signed-volume validation.
  e=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
  _,counts=np.unique(e,axis=0,return_counts=True)
  assert np.all(counts==2),(label,'not closed',np.unique(counts,return_counts=True))
  u=v-v.mean(axis=0)
  volume=np.einsum('ij,ij->i',u[f[:,0]],np.cross(u[f[:,1]],u[f[:,2]])).sum()/6
  assert abs(volume)>1e-10,(label,volume)
  if volume<0:f=f[:,::-1];volume=-volume
  # All shared edges should be opposite winding.
  de=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]); k=np.ravel_multi_index((np.minimum(de[:,0],de[:,1]),np.maximum(de[:,0],de[:,1])),(len(v),len(v))); weights=np.where(de[:,0]<de[:,1],1,-1)
  _,inv=np.unique(k,return_inverse=True);assert np.max(np.abs(np.bincount(inv,weights=weights)))<1e-6,(label,'winding')
  assert np.min(np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1))>1e-9,(label,'degenerate')
  v0=len(self.V);f0=len(self.F)
  self.V.extend(v.tolist());self.F.extend((f+v0).tolist());self.M.extend(ms)
  self.parts.append(dict(name=label,vertices=len(v),triangles=len(f),vertexStart=v0,triangleStart=f0,volumeM3=float(volume)))
 def box(self,c,u,v,w,m,label):
  c,u,v,w=map(np.asarray,(c,u,v,w));vtx=[c+i*u+j*v+k*w for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
  self.add(vtx,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m,label)
 def tube(self,a,b,r,m,label,rect=False,r2=None):
  a,b=np.asarray(a),np.asarray(b);d=b-a;d/=np.linalg.norm(d)
  basis=np.array([0.,1.,0.]) if abs(d[1])<.95 else np.array([1.,0.,0.])
  u=np.cross(d,basis);u/=np.linalg.norm(u);v=np.cross(d,u)
  n=4 if rect else 10;ts=np.arange(n)*2*np.pi/n+(np.pi/4 if rect else 0)
  q=np.cos(ts)[:,None]*u+np.sin(ts)[:,None]*v
  if r2 is None:r2=r
  vtx=np.r_[a+q*r,b+q*r2]
  self.add(vtx,[tuple(reversed(range(n))),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n)for i in range(n)],m,label)
 def strip(self,p,h,n,left,right,thickness,m,label,top_split=False):
  # Closed trapezoidal swept girder; broad side chamfer.
  # Cross-section clockwise viewed along local horizontal tangent.
  L=np.broadcast_to(left,len(p)); R=np.broadcast_to(right,len(p))
  # 6 verts: three top faces, then chamfered lower edges.
  # Engineering alternative uses 3m cycle lane envelope plus rail/divider
  # where the broad shared deck is modeled; not an as-built lane survey.
  f1=np.minimum(3.35/np.maximum(R-L,1e-4),.73) if ENGINEERING and top_split else np.full(len(p),.43)
  f2=np.minimum(f1+.045,.85) if ENGINEERING and top_split else np.full(len(p),.49)
  fpos=[np.zeros(len(p)),f1,f2,np.ones(len(p))]
  top=np.stack([p+n*(L[:,None]+(R-L)[:,None]*f[:,None]) for f in fpos],axis=1)
  base=np.stack([p+n*(L*.67)[:,None],p+n*(R*.67)[:,None]],axis=1)
  # top left to right then bottom right to left
  vv=np.concatenate([top,base[:,::-1]],axis=1)
  y=np.column_stack([np.repeat(h[:,None],4,axis=1),np.repeat((h-thickness)[:,None],2,axis=1)])
  v=np.stack([vv[:,:,0],y,vv[:,:,1]],axis=-1).reshape(-1,3)
  ns=6; faces=[tuple(reversed(range(ns)))]
  mats=[2]
  for i in range(len(p)-1):
   ss=i*ns;wide=(R[i]-L[i]+R[i+1]-L[i+1])/2>4.4
   for j in range(ns):
    k=(j+1)%ns;faces.append((ss+j,ss+k,ss+ns+k,ss+ns+j))
    mats.append((0 if j==0 else 7 if j==1 else 1) if j<3 and top_split and wide else m if j<3 else 5 if j==4 else 2)
  faces.append(tuple((len(p)-1)*ns+k for k in [5,0,1,2,3,4]));mats.append(2)
  self.add(v,faces,mats,label)
 def rails(self,p,h,n,width,label,open_interval=None,station=None,sideonly=None):
  # Factual design silver-gray faces/light-green lateral faces; dimensions inferred.
  n0=len(self.parts); sides=[-1,1] if sideonly is None else [sideonly]
  for side in sides:
   qq=p+n*(side*(width/2-.035))[:,None]
   for i in range(len(p)-1):
    if open_interval and side==open_interval[2] and station[i+1]>open_interval[0] and station[i]<open_interval[1]:continue
    self.tube(w3(qq[i],h[i]+1.13),w3(qq[i+1],h[i+1]+1.13),.042,4,f'{label} cap')
   # nearest interpolated points along cumulative path are accurate enough for individual fins.
   ss=cumulative(qq);t=np.arange(0,ss[-1]+1e-6,.145)
   for x in t:
    i=int(np.clip(np.searchsorted(ss,x)-1,0,len(ss)-2));f=(x-ss[i])/max(ss[i+1]-ss[i],1e-8)
    if open_interval and station is not None and side==open_interval[2]:
     s0=station[i]+f*(station[i+1]-station[i])
     if open_interval[0]<=s0<=open_interval[1]:continue
    q=qq[i]+f*(qq[i+1]-qq[i]);y=h[i]+f*(h[i+1]-h[i]);fn=n[i]+f*(n[i+1]-n[i]);fn/=np.linalg.norm(fn);ft=np.array([fn[1],-fn[0]])
    self.box(w3(q,y+.56),w3(ft*.026,0),np.array([0,.56,0]),w3(fn*.045,0),[4,4,3,3,3,3],f'{label} pale fins')
  return len(self.parts)-n0
 def save(self,path):
  v=np.array(self.V,np.float32);f=np.array(self.F,np.int32);m=np.array(self.M,np.int16)
  # Check actual exported precision, not only double-precision construction.
  normal=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
  assert np.isfinite(v).all() and (normal>1e-8).all()
  np.savez_compressed(path,vertices=v,triangles=f,material_ids=m)
  return dict(verts=len(v),triangles=len(f),closedPositiveComponents=len(self.parts),minTriangleDoubleAreaM2=float(normal.min()),materialTriangles={MAT[i]['name']:int((m==i).sum())for i in np.unique(m)},boundsXYZ=[v.min(0).tolist(),v.max(0).tolist()])
# Actual mapped OSM chain verified by shared end IDs. This is primarily tagged cycleway, not a pedestrian-access certification.
ids=['1168223631','964420075','964420076','1167918418']; raw,sections=chain(ids);sraw=cumulative(raw)
sn,p=sample(raw,.75);p=smooth(p,2);n,tn=perp(p)
# Bridge deck elevation: explicit illustrative local grade model. Absolute engineering datum unknown.
# Northern spiral passes over itself: positive vertical separation checked below.
# Central platform provisional ~4.8m above adopted grade; photo at 1143/723 roughly +4m prior.
knots=[(0,0),(16,.15),(42,1.03),(108,4.05),(146,4.8),(180,4.9),(250,4.55),(300,4.75),(380,5.05),(427,4.72),(455,3.67),(515.202694427125,.0)]
if ENGINEERING:
 # Full engineering text specifies relative north cycle approach4.54m to roof9.60m,
 # southern cycle approach5.96m, maximum deck10.2m. Only these relative
 # elevations are source facts; location of plateau/high point within
 # OSM station chain and mapping to shared ground remain provisional.
 knots=[(0,0),(16,.20),(42,1.10),(108,4.35),(145,5.06),(195,5.06),(250,5.06),(300,5.30),(350,5.66),(379,5.66),(420,5.06),(455,4.40),(485,3.00),(515.202694427125,1.42)]
h=BASE+profile(sn,knots)
# Conservative mapped path widths; engineering report 2.7m through 14.6m, published typical 6-7m.
# Main line returned from OSM is cycle lane; widen only in central area as reconstruction hypothesis.
wknots=[(0,3.0),(145,3.0),(165,4.0),(195,6.0),(250,6.3),(300,6.5),(320,6.5),(347,8.5),(362,10.5),(386,8.0),(410,6.4),(450,5.8),(485,4.0),(515.202694427125,3.0)]
if ENGINEERING:
 # Published lane widths: cycle 3m, walk and jog each1.5-2m;
 # published standard clear width7.7 with rails .35 each.
 # Unknown actual station width schedule, held conservatively at loops.
 wknots=[(0,5.2),(145,5.2),(165,6.0),(195,8.4),(250,8.4),(300,8.4),(320,8.4),(342,12.8),(357,14.6),(379,10.6),(410,8.4),(450,7.0),(485,5.0),(515.202694427125,3.7)]
width=profile(sn,wknots)
# Limit width on sharp turns to prevent local offset inversion.
angle=np.unwrap(np.arctan2(tn[:,1],tn[:,0]));k=np.abs(np.gradient(angle,sn))
width=np.minimum(width, np.maximum(2.7,0.92/np.maximum(k,.0001)))
# Check nearby non-adjacent centerlines. Deck thickness .68m; guard 1.13m accounted for.
dist=np.linalg.norm(p[:,None]-p[None,:],axis=-1); sd=np.abs(sn[:,None]-sn[None,:])
near=(dist<(width[:,None]+width[None,:])/2+.05)&(sd>15.)
pairs=np.argwhere(np.triu(near,1)); vertical=np.abs(h[pairs[:,0]]-h[pairs[:,1]]) if len(pairs) else np.array([999])
clear=vertical-.68-1.15
# Main spiral model requires >0.2m between guard top and upper girder.
assert clear.min()>.20,('non-local cross-over guard clearance',float(clear.min()))
# Actual stair junction mapped node, preserve road-to-stair topology.
stair,nid,st=way('1168223632');d,e,f,stairs=closest_path(stair[0],p,sn)
assert d<.7
# Signed branch direction relative to deck cross vector.
j=int(np.argmin(np.abs(sn-stairs)));side=1 if (stair[1]-stair[0])@n[j]>0 else -1
# Locate actual crossing of mapped stair path and the inferred deck edge before opening its candidate guard.
tt,sp=sample(stair,.10);ss=cumulative(stair)
start_idx=None
for i,q in enumerate(sp):
 dd,ix,ff,sv=closest_path(q,p,sn);wh=np.interp(sv,sn,width)
 if sv>stairs-7 and abs(sv-stairs)<12 and dd>wh/2+.12:
  start_idx=i;break
assert start_idx is not None
ststart=float(tt[start_idx]);total=float(tt[-1])
_,edge_i,_,edge_station=closest_path(sp[start_idx],p,sn)
fd=(sp[start_idx+1]-sp[start_idx-1]);fd/=np.linalg.norm(fd)
rail_halfgap=2.45/abs(fd@n[edge_i])/2+.1
assert rail_halfgap<3.0
rail_gap=(edge_station-rail_halfgap,edge_station+rail_halfgap,side)
m=Mesh();m.strip(p,h,n,-width/2,width/2,.68,0,'mapped main swept steel box girder',top_split=True)
railparts=m.rails(p,h,n,width,'main deck',rail_gap,sn)
# Source-described tree-like Y composite piers, visually inferred spacing and dimensions.
# Keep pier feet out of nearby mapped ferry passages/roads and the spiral's overlapping lower deck.
access=[]
for w0 in ['964420101','964420102','914661626','914661625','964420109','964420084','964420085','964420086','964420082','1168223632']:
 q,_,_=way(w0); access.append(q)
# Avoid known ferry terminal building polygon as well.
terminal,_,_=way('10639412')
pier_stations=[]; skipped=[]
for s0 in np.arange(19.,sn[-1]-15,20.):
 ii=int(np.argmin(abs(sn-s0)));q=p[ii];y=h[ii]
 if y-BASE<1.75:skipped.append([float(s0),'too low']);continue
 # Other bridge level would intersect legs; need exact survey there, omit support.
 near_lower=(np.linalg.norm(p-q,axis=1)<6)&(abs(sn-sn[ii])>15)&(h<h[ii]-.5)
 if near_lower.any():skipped.append([float(s0),'loop lower deck']);continue
 if min(closest_path(q,path)[0] for path in access)<3.5:skipped.append([float(s0),'near mapped pedestrian access']);continue
 if closest_path(q,terminal)[0]<4.:skipped.append([float(s0),'near mapped terminal building']);continue
 # Support geometry: narrower pier trunk, split arms supporting both sides; no extrapolated exact pile placement.
 v0=w3(q,BASE+.08);mid=w3(q,BASE+(y-BASE-.68)*.48);top=y-.68
 m.box(w3(q,BASE+.1),np.array([.54,0,0]),np.array([0,.1,0]),np.array([0,0,.54]),6,'inferred foundation cap')
 m.tube(v0,mid,.30,2,'inferred Y composite center pier',rect=True)
 for sign in [-1,1]:m.tube(mid,w3(q+n[ii]*width[ii]*.31*sign,top),.24,2,'inferred Y composite branch',rect=True,r2=.34)
 pier_stations.append(float(sn[ii]))
# Main rail finite cap sections; end points not presumed connected to real grade yet.
mainstats=m.save(D/'main-deck-mesh.npz')
# Separate candidate stair: mapped 22.9m plan, rise determined only by chosen profile.
# Start tread after crossing from cycle centerline to the chosen deck edge (computed above).
# 1m landing at edge, then three inferred very shallow stair flights with flat rest landings.
remain=total-ststart;top_height=float(np.interp(edge_station,sn,h));rise=top_height-BASE
steps=int(np.ceil(rise/.17));riser=rise/steps;stairwidth=2.45
# allocate 11/10-ish steps with actual inferred .34m nominal stair treads; reserve enough space for landing.
flight_counts=[steps//3,steps//3,(steps-2*(steps//3))]
tread=.34;fl=steps*tread;free=remain-fl
assert free>=2.5,('insufficient mapped span for inferred stair',remain,steps,free)
# Piecewise levels: each stair tread is explicit solid slab. Avoid visible holes by continuous shared footprints.
m2=Mesh();bounds=[];cur=max(0.,ststart-.35);level=top_height
# First landing transitions from deck; approximate overlap .35 allows contiguous top.
land=[min(1.25,free*.20),free*.31,free*.31,free*.18]
adjust=(remain+.35)-(fl+sum(land));land[-1]+=adjust
def at(s):
 return np.array([np.interp(s,tt,sp[:,i]) for i in (0,1)])
def tread_block(a,b,y,label):
 cp0,cp1=at(a),at(b);dir=(cp1-cp0)/np.linalg.norm(cp1-cp0);nn=np.array([-dir[1],dir[0]])
 # Closed beam-like trapezoid underneath tread.
 V=[w3(cp0+nn*stairwidth/2,y),w3(cp0-nn*stairwidth/2,y),w3(cp1-nn*stairwidth/2,y),w3(cp1+nn*stairwidth/2,y),
    w3(cp0+nn*stairwidth/2,y-.26),w3(cp0-nn*stairwidth/2,y-.26),w3(cp1-nn*stairwidth/2,y-.26),w3(cp1+nn*stairwidth/2,y-.26)]
 m2.add(V,[(0,1,2,3),(7,6,5,4),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)],11,label)
 bounds.append((a,b,y))
tread_block(cur,cur+land[0],level,'candidate top landing');cur+=land[0]
for i,count in enumerate(flight_counts):
 for k in range(count):
  level-=riser;tread_block(cur,cur+tread,level,'inferred stair tread');cur+=tread
 nxt=min(total,cur+land[i+1]);tread_block(cur,nxt,level,'inferred rest landing');cur=nxt
assert abs(level-BASE)<1e-6 and abs(cur-total)<.002
# Sloped rails along actual mapped branch contour (continuous top handrail).
rt=np.linspace(max(0.,ststart-.35),total,math.ceil((remain+.35)/.8)+1);rp=np.array([at(x)for x in rt]);rn,unit=perp(rp)
rh=np.array([next((z for a,b,z in bounds if a-1e-6<=x<=b+1e-6),BASE)for x in rt])
for side0 in [-1,1]:
 q=rp+rn*side0*(stairwidth/2-.09)
 for i in range(len(q)):
  m2.tube(w3(q[i],rh[i]-.02),w3(q[i],rh[i]+1.06),.031,10,'inferred stair upright')
  if i:m2.tube(w3(q[i-1],rh[i-1]+1.06),w3(q[i],rh[i]+1.06),.034,10,'inferred stair rail')
ststats=m2.save(D/'stair-1168223632-candidate.npz')
# Separately mapped north pedestrian branch. No rendering selection because bridge-to-main overlaps are height-ambiguous.
braw,bsect=chain(['964420084','964420085','964420086','964420082']);bs,bp=sample(braw,.65);bp=smooth(bp,2);bn,_=perp(bp)
qjoin=closest_path(braw[-1],p,sn);jheight=float(np.interp(qjoin[-1],sn,h))
# Provisional branch approaches level from grade +2.2; endpoint matches main deck.
bh=BASE+np.linspace(.83 if ENGINEERING else 2.2,jheight-BASE,len(bp));bw=np.full(len(bp),2.8);m3=Mesh();m3.strip(bp,bh,bn,-bw/2,bw/2,.48,1,'north mapped pedestrian branch provisional',top_split=False);m3.rails(bp,bh,bn,bw,'north pedestrian branch')
bstats=m3.save(D/'north-footway-separate-unselected.npz')
bD=np.linalg.norm(bp[:,None]-p[None,:],axis=-1);bNear=bD<(bw[:,None]+width[None,:])/2; bNear[:,-3:]=False; bVert=np.abs(bh[:,None]-h[None,:]);ambiguous=int((bNear&(bVert<2.5)).sum())
# Fidelity audit against raw straight-line OSM chain, retaining approximate physical curve.
deviation=np.array([closest_path(q,raw)[0]for q in p]);slope=np.abs(np.gradient(h,sn))
photo=(np.array([121.498147,31.233203])-OR)*S;pd,pi,pf,ps=closest_path(photo,p,sn)
rep={'status':'engineering-relative physical candidate (separate variant), NOT accepted walkable access or photoreal reconstruction' if ENGINEERING else 'physical source-informed candidate, NOT accepted walkable access or photoreal reconstruction',
 'sources':{'map':'© OpenStreetMap contributors, ODbL1.0, existing Dec 2026 corridor export',
 'architectDesignReferenceOnly':'https://www.archdaily.com/989259/dongchang-elevated-passage-atelier-z-plus',
 'architectChineseReferenceOnly':'https://www.archiposition.com/items/20220919022057',
 'structureConsultantReferenceOnly':'https://and-structure.com/ch/project-79',
 'engineeringDimensions':'https://journals.viserdata.com/index.php/ec/article/viewFile/219/209#page=3',
 'officialFerryAddress':'https://english.shanghai.gov.cn/en-Transportation/20250910/65267b72530645bdacc119d56380d363.html',
 'sourcePhotoCandidate':'https://commons.wikimedia.org/wiki/File:Shanghai,_30_June_2024_(170).jpg',
 'historicalPierOnly':[{'url':'https://commons.wikimedia.org/wiki/File:Dongchang_Road_Pier_Building.jpg','license':'CC BY-SA 3.0','creator':'WQL','date':'2018-12-01','role':'prior to final bridge completion'},
  {'url':'https://commons.wikimedia.org/wiki/File:陆家嘴东昌路渡口.jpg','license':'CC BY-SA 4.0','creator':'钉钉','date':'2022-06-26','role':'prior to documented 2026 landing replacement'}]},
 'factualConstraints':{'publishedOverallLengthM':515,'mappedChainLengthM':float(sraw[-1]),'engineeringSpanBranchesM':{'main':241.5,'north_c':99.4,'north_d':48,'south_a':71,'south_b':44},'publishedWidthsM':[2.7,14.6],'publishedTypicalClearWidthM':[6,7],'engineeringAreaM2':3570,'publishedLowestBeamDatumM':4.1,'publishedMaximumDeckDatumM':10.2,'engineeringDatumTransformKnown':False,'engineeringRelativeElevationKnown':{'northCycleRunningApproach':4.54,'northWalkingApproach':5.37,'parkingRoof':9.60,'southCycleApproach':5.96,'southRunningWalkingApproach':6.23,'maximumDeck':10.2,'datumOffsetToSceneAssumedIfEngineeringVariant':BASE-4.54 if ENGINEERING else None},'engineeringPlazaSoffitClearanceDesignM':4.5,'standardClearWidthM':7.7,'bikeLaneWidthM':3.,'runningWalkingLaneWidthRangeM':[1.5,2.],'railingWidthEachSideM':.35,'plannedPierCount':27,'structure':'steel-box continuous girder with Y-shaped composite steel piers; rectangular aluminum fins silver-gray front, pale-green sides','designFeaturesNotYetModeled':'actual light well, detailed Fudu deck planting/platform, split lanes and C-loop geometry; support positions not surveyed'},
 'frame':{'originWGS84':O,'groundDatumYInferred':BASE,'heightProfileRelativeToNominalGroundM':knots,'widthProfileAssumed':wknots,'mainDeckThicknessAssumedM':.68,'usesRelativeEngineeringProfile':ENGINEERING,'southEndpointSceneGroundMismatchM':float(h[-1]-BASE),'plazaNominalSoffitAboveAdoptedFlatGroundMinM':float(np.min(h[(sn>=310)&(sn<=390)]-BASE-.68))},
 'main':{'wayChain':sections,'physicalMesh':mainstats,'resampledCenterlineSampleCount':len(p),'curveDeviationMaxM':float(deviation.max()),'curveDeviationP95M':float(np.percentile(deviation,95)),'widthMinMaxM':[float(width.min()),float(width.max())],'curveCappedWidthSampleCount':int((width<profile(sn,wknots)-.001).sum()),'heightMinMaxY':[float(h.min()),float(h.max())],'maxLongitudinalGrade':float(slope.max()),'nonAdjacentPlanOverlapPointPairs':len(pairs),'minimumModeledOverlapSurfaceDeltaM':float(vertical.min()),'minimumModeledCrossOverGuardToGirderClearanceM':float(clear.min()),'physicalModelGuardRailApproxM':1.13,'guardFinsAndCapComponents':railparts,'inferredSupportStationsM':pier_stations,'skippedSupportCandidates':skipped,'publicPedestrianAccessCertified':False,
 'candidateCameraRouteEvidence':[{'stationM':float(sn[i]),'deckXYZ':w3(p[i],h[i]).tolist(),'eyeXYZ':w3(p[i],h[i]+1.65).tolist(),'widthM':float(width[i])}for i in range(0,len(p),max(1,len(p)//30))],
 'source2024PhotoDistanceToCycleModelM':pd,'sourcePhotoNearestModeledStationM':ps,'sourcePhotoDeckYAtNearest':float(np.interp(ps,sn,h)),'sourcePhotoPositionErrorReportedM':22.1087},
 'stairs':{'way':'1168223632','publishedOSMTags':st,'startNode':nid[0],'endNode':nid[-1],'actualPlanLengthM':total,'mappedStartAndEndXZ':stair[[0,-1]].tolist(),'mainStationM':stairs,'railGapCandidate':rail_gap,'inferredDeckEdgeStationM':edge_station,'candidateDeckEdgeDistanceAlongMappedStairM':ststart,'assumedRiseM':rise,'assumedRisers':steps,'riserM':riser,'treadDepthM':tread,'approxRestLandingLengthsM':land,'mesh':ststats,'connectedMapFootwayToFerry':['914661626','964420102','964420101'],'notVerified':'No actual stair dimensions, bottom landing level, station gate connection, opening, or route authorization established.'},
 'branch':{'wayChain':bsect,'mesh':bstats,'status':'UNSELECTED, height and overlap ambiguity; do not integrate unless resolved','overlapNearMainPointPairs':ambiguous,'modeledEndHeightMatchesMain':float(abs(bh[-1]-jheight))},
 'materials':MAT,
 'limits':['No source textures included; photo and architects’ drawings only factual/reference sources.','Actual walking, stair, pavement levels and bridge geometry uncalibrated.','One mapped elevated route centerline is tagged cycleway. Walk lane physical width and exact division uncertain.','No proof of safe or accessible real navigation, exact entrance, public ferry queue, tender/pontoon or actual door positions.','Current bridge topology and shape arise from OSM plus documented dimensions, not survey/reconstruction.']}
(D/'dongchang-passage-public.json').write_text(json.dumps(rep,ensure_ascii=False,indent=2))
np.savez_compressed(D/'centerline-private-reference.npz',station=sn,xz=p,Y=h,width=width,rawXZ=raw,stairXZ=stair,footwayXZ=bp)
print(json.dumps({'main':mainstats,'stairs':ststats,'branch':bstats,'mappedLengthM':sraw[-1],'minOverlapClearance':clear.min(),'maxCurveError':deviation.max(),'maxSlope':slope.max(),'ambiguousBranchPairs':ambiguous,'stairRise':rise},indent=2))
