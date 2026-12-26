"""Source-led Mingzhu Ring physical geometry. OSM centerline (ODbL);
engineering published ring dimensions and 2023/2026 visual reference.
No exact support/connector elevations known; candidate access geometry
is explicitly inferred, do not represent as verified public-access path."""
import numpy as np,json,math,xml.etree.ElementTree as ET
from pathlib import Path
P=Path('quality-pilot-387/journey-expansion-1493');D=P/'pearl-ring-physical-1523';D.mkdir(exist_ok=True)
g=json.load(open(P/'journey-map-plan-1493-public.json'));o=g['originWGS84'];root=ET.parse(P/'map/pearl-context.osm').getroot();ns={q.get('id'):(float(q.get('lon')),float(q.get('lat')))for q in root.findall('node')};ways={q.get('id'):q for q in root.findall('way')}
def xy(id):
 a=np.array([ns[q.get('ref')]for q in ways[str(id)].findall('nd')]);a[:,0]=(a[:,0]-o['lon'])*o['metersPerDegLon'];a[:,1]=(o['lat']-a[:,1])*o['metersPerDegLat'];return a
v=xy(48876367);m=np.linalg.lstsq(np.c_[2*v[:-1],np.ones(len(v)-1)],np.sum(v[:-1]**2,axis=1),rcond=None)[0];C=m[:2];R=58.75;W=9.7;Y=-3.43+7.9;ground=-3.43
N=720;A=np.arange(N)*2*np.pi/N;step=2*np.pi/N
V=[];F=[];M=[]
# Materials 0 stone paving, 1 painted steel girder, 2 dark planter body,
# 3 stainless/painted rail, 4 vegetation green, 5/6/7 pink/red flowers,
# 8 concrete support, 9 tread, 10 dark soil. Color physically shaded.
def mesh(v,f,mi):
 k=len(V);V.extend(v);F.extend([tuple(k+i for i in q)for q in f]);M.extend(mi if isinstance(mi,list)else [mi]*len(f))
def ring_section(profile,material,theta=A,closed=True):
 # profile [(radius,y)] closed cross-section, full length periodic.
 n=len(theta);k=len(profile);v0=[]
 for u in theta:
  for r,y in profile:v0.append((C[0]+r*math.cos(u),y,C[1]+r*math.sin(u)))
 f=[]
 for i in range(n if closed else n-1):
  j=(i+1)%n
  for a in range(k):
   b=(a+1)%k;f.append((i*k+a,j*k+a,j*k+b,i*k+b))
 if not closed:
  # rectangular section cap, profile always 4 vertices for partial.
  assert k==4;f.extend([(3,2,1,0),tuple((n-1)*k+i for i in range(k))])
 mesh(v0,f,material)
def box(center,v1,v2,v3,mat):
 p=np.array(center);a=np.array(v1);b=np.array(v2);c=np.array(v3)
 q=[tuple(p+i*a+j*b+k*c)for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 mesh(q,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],mat)
def frame(t,r,y,dr,dt,dy,mat):
 er=np.array([math.cos(t),0,math.sin(t)]);et=np.array([-math.sin(t),0,math.cos(t)]);q=np.array([C[0],y,C[1]])+er*r;box(q,er*dr/2,et*dt/2,np.array([0,dy/2,0]),mat)
# Entire structural walking surface separate from lower tapered girder.
ring_section([(R-W/2,Y),(R+W/2,Y),(R+W/2,Y-.24),(R-W/2,Y-.24)],0)
ring_section([(R-4.25,Y-.24),(R+4.25,Y-.24),(R+1.55,Y-1.70),(R-1.55,Y-1.70)],1)
# Connected mapped walk branches. Heights/widths reflect source contract
# and are approximate. Paths with sharp bends retained, no teleport.
branchIDs=['63127625','104439072','104439075','104441053','104441056','166125933','166125934','166125936']
branches=[];openings=[]
for id in branchIDs:
 b=xy(id);r=np.linalg.norm(b-C,axis=1)
 if abs(r[-1]-R)<abs(r[0]-R):b=b[::-1]
 tags={x.get('k'):x.get('v')for x in ways[id].findall('tag')};isWalk=tags.get('highway')=='footway';width=9.0 if id=='104439072'else 3.8;ang=math.atan2(b[0,1]-C[1],b[0,0]-C[0]);opening=(width+1.25)/(2*(R+W/2));openings.append((ang,opening));L=np.linalg.norm(np.diff(b,axis=0),axis=1);length=float(L.sum());cum=np.r_[0,np.cumsum(L)]
 if isWalk:
  # Level bridge walkway, mapped continuation endpoint not certified.
  for i in range(len(b)-1):
   a0,a1=b[i:i+2];delta=a1-a0;l=np.linalg.norm(delta);t=delta/l;normal=np.array([-t[1],t[0]]);mid=(a0+a1)/2
   box((mid[0],Y-.18,mid[1]),(t[0]*l/2,0,t[1]*l/2),(normal[0]*width/2,0,normal[1]*width/2),(0,.18,0),0)
  branches.append({'way':id,'kind':'mapped elevated footway candidate','centerlineLengthM':length,'widthM':width,'validatedPublicAccess':False})
 else:
  # Physical sample treads along mapped stair/esc stair centerline,
  # grade and orientation inferred. First 4.85m on ring deck level.
  clearStart=min(5.2,length*.30);run=length-clearStart;steps=math.ceil((Y-ground)/.175)
  for i in range(steps):
   aa=clearStart+run*i/steps;bb=clearStart+run*(i+1)/steps;mid=(aa+bb)/2
   j=min(np.searchsorted(cum,mid,side='right')-1,len(L)-1);u=(mid-cum[j])/L[j];c0=b[j]*(1-u)+b[j+1]*u;t=(b[j+1]-b[j])/L[j];normal=np.array([-t[1],t[0]]);h=Y-(Y-ground)*(i+1)/steps
   box((c0[0],h-.12,c0[1]),(t[0]*(bb-aa)/2,0,t[1]*(bb-aa)/2),(normal[0]*width/2,0,normal[1]*width/2),(0,.12,0),9)
  branches.append({'way':id,'kind':'mapped stairs/conveying candidate; estimated treads','centerlineLengthM':length,'treads':steps,'widthM':width,'validatedPublicAccess':False})
def isOpen(t):return any(abs(math.atan2(math.sin(t-a),math.cos(t-a)))<hw for a,hw in openings)
# Individual 1.0m segments make openings on outward ring only. The
# inward edge remains continuous. Current photos show dark planter body
# and pink flowers; absent around stair mouths.
rng=np.random.default_rng(1523);segment=2*np.pi/360
for side in [-1,1]:
 for i in range(360):
  t=i*segment
  if side==1 and isOpen(t):continue
  radius=R+side*(W/2-.50);l=radius*segment
  frame(t,radius,Y+.31,.76,l+.015,.62,2)
  frame(t,radius,Y+.63,.70,l,.07,10)
  # Twin stainless rails and vertical bars, dark lower metal planter.
  for h in [Y+.89,Y+1.17]:frame(t,R+side*(W/2-.09),h,.055,l+.02,.055,3)
  if i%2==0:frame(t,R+side*(W/2-.09),Y+.80,.075,.075,.80,3)
  # Dense shielded flowers, not duplicate photos/person images.
  for k in range(5):
   et=(k-.5*4)*l/5;u=t+et/radius;rad=radius+rng.uniform(-.27,.27)
   frame(u,rad,Y+.69,rng.uniform(.15,.29),rng.uniform(.17,.31),rng.uniform(.12,.22),4)
   for j in range(3):
    clr=int(rng.choice([5,6,7],p=[.55,.30,.15]));frame(u+rng.uniform(-.003,.003),rad+rng.uniform(-.08,.08),Y+.80+rng.uniform(-.03,.09),rng.uniform(.075,.14),rng.uniform(.075,.14),rng.uniform(.045,.10),clr)
# Footings not surveyed. Put a limited number of steel/concrete supports
# near mapped landscaped areas estimated from aerial, not on arbitrary
# roads claimed exact. Equally spaced candidate pier positions.
for i in range(10):
 t=2*np.pi*(i+.35)/10
 frame(t,R,Y-1.70-(Y-1.70-ground)/2,2.0,1.8,Y-1.70-ground,8)
# Clear strip up to 7.5m within outer geometry. Route navigability only
# on ring loop; branch connectivity to each real attraction not verified.
nav=[]
for t in np.linspace(0,2*np.pi,721):
 nav.append({'theta':float(t),'centerXYZ':[float(C[0]+R*math.cos(t)),Y,float(C[1]+R*math.sin(t))],'walkMinR':R-3.75,'walkMaxR':R+3.75})
# All actual mesh faces quads; primitive shell test: undirected edges
# should be incident exactly twice inside each component.
V=np.asarray(V,'f4');F=np.asarray(F,'i4');M=np.asarray(M,'i2')
a=np.sort(np.column_stack([F.reshape(-1),np.roll(F,-1,axis=1).reshape(-1)]),axis=1);_,inc=np.unique(a,axis=0,return_counts=True)
rep={'centerXZ':C.tolist(),'osmWay':'https://www.openstreetmap.org/way/48876367','mapPolylineLengthM':float(np.linalg.norm(np.diff(v,axis=0),axis=1).sum()),'publishedDiameterM':2*R,'publishedDeckWidthM':W,'publishedReference':'https://www.cnssce.org/32/201301/1596.html','diameterCircumferenceM':2*np.pi*R,'deckY':Y,'assumedGradeY':ground,'publishedDeckHeightPriorM':7.9,'girderHeightM':1.7,'clearanceM':Y-1.7-ground,'candidateClearWidthM':7.5,'routeSamples':len(nav),'routeClosed':bool(np.linalg.norm(np.array(nav[0]['centerXYZ'])-np.array(nav[-1]['centerXYZ']))<1e-6),'branchCandidates':branches,'vertices':len(V),'quads':len(F),'edgeIncidenceTwo':bool(np.all(inc==2)),'limits':'Map/published ring center and dimensions; railing, 2026 flower trays, pier placement and connector stair dimensions inferred from actual source appearance/OSM; no surveyed 3D access, no whole route playable. Piers need road conflict audit before selection. No source imagery baked.'}
np.savez_compressed(D/'ring-physical-1523-mesh.npz',V=V,F=F,M=M);(D/'ring-physical-1523-public.json').write_text(json.dumps(rep,indent=2));(D/'ring-nav-1523-private.json').write_text(json.dumps(nav))
print(rep,flush=True)
