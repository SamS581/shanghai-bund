"""Evidence-constrained but APPROXIMATE Shanghai Tower 118F ring interior.
No private/photo texture bytes in generated mesh. x east, y up, z south.
Run: python quality-pilot-387/journey-expansion-1493/shanghai-118f-interior-prototype/build_118f.py
Requires numpy. Produces NPZ triangle geometry and public JSON audit.
"""
from pathlib import Path
import math, json, hashlib, xml.etree.ElementTree as ET
import numpy as np
D=Path(__file__).resolve().parent; P=D.parent
o=json.load(open(P/'journey-map-plan-1493-public.json'))['originWGS84']
r=ET.parse(P/'map/journey-corridor.osm').getroot()
nodes={x.get('id'):(float(x.get('lon')),float(x.get('lat'))) for x in r.findall('node')}
w=r.find("way[@id='165792123']")
p=np.array([nodes[x.get('ref')] for x in w.findall('nd')])[:-1]
p[:,0]=(p[:,0]-o['lon'])*o['metersPerDegLon'];p[:,1]=(o['lat']-p[:,1])*o['metersPerDegLat']
def area(a):return abs(np.sum(a[:,0]*np.roll(a[:,1],-1)-a[:,1]*np.roll(a[:,0],-1))*.5)
# Threefold harmonic approximation to the mapped (not surveyed tower-shaft) outline.
q=np.roll(p,-1,axis=0); cross=p[:,0]*q[:,1]-q[:,0]*p[:,1]
C=np.sum((p+q)*cross[:,None],axis=0)/(3*cross.sum())
v=p-C; a=np.arctan2(v[:,1],v[:,0]); rr=np.linalg.norm(v,axis=1)
X=np.column_stack([np.ones(len(a)),np.cos(3*a),np.sin(3*a),np.cos(6*a),np.sin(6*a)])
coef=np.linalg.lstsq(X,rr,rcond=None)[0]
t=np.arange(1440)*2*np.pi/1440
R=coef[0]+coef[1]*np.cos(3*t)+coef[2]*np.sin(3*t)+coef[3]*np.cos(6*t)+coef[4]*np.sin(6*t)
# Approximate taper and twist. Not a recovered 118F floorplan.
scale=.60; twist=math.radians(107)
profile=np.column_stack([R*np.cos(t+twist),R*np.sin(t+twist)])*scale
profile*=math.sqrt(area(p)*scale**2/area(profile))
ds=np.linalg.norm(np.roll(profile,-1,axis=0)-profile,axis=1); arc=np.r_[0,np.cumsum(ds)]
L=arc[-1]; N=round(L/1.45)
target=np.arange(N)*L/N; ext=np.vstack([profile,profile[:1]])
outer=np.column_stack([np.interp(target,arc,ext[:,i]) for i in (0,1)])
# Ring public deck area constrained to >1000m² per owner; exact width/core unknown.
core_factor=math.sqrt(1-1150/area(outer)); core=outer*core_factor
grade=json.load(open(P/'elevated-city-1506/city-mesh-1510-public.json'))['groundDatumY']
Y=grade+546.; H=4.25
V=[];F=[];M=[]
mats=[
 dict(name='polished muted charcoal stone',rgb=[.19,.205,.22],roughness=.34,metallic=0),
 dict(name='ceiling perforated gray panels',rgb=[.25,.265,.27],roughness=.68,metallic=.15),
 dict(name='silver window mullions',rgb=[.48,.51,.53],roughness=.30,metallic=.8),
 dict(name='black mullion trim and handrail',rgb=[.034,.039,.04],roughness=.40,metallic=.65),
 dict(name='clear glass',rgb=[.91,.96,.98],roughness=.04,metallic=0,transmission=1,ior=1.45),
 dict(name='window sill silver',rgb=[.36,.39,.41],roughness=.38,metallic=.6),
 dict(name='neutral estimated core and elevator lobby walls',rgb=[.34,.34,.345],roughness=.67,metallic=0),
 dict(name='recessed dark downlight trim',rgb=[.05,.05,.055],roughness=.60,metallic=.2),
 dict(name='downlight diffuser',rgb=[.90,.89,.84],roughness=.4,metallic=0,emission=[3.,2.9,2.6]),
 dict(name='brushed steel elevator doors',rgb=[.43,.45,.47],roughness=.33,metallic=.85),
]
def xyz(k,y):return [float(C[0]+k[0]),float(Y+y),float(C[1]+k[1])]
def add(v,f,m):
 k=len(V);V.extend(v)
 for face in f:
  for j in range(1,len(face)-1):
   F.append((k+face[0],k+face[j],k+face[j+1]));M.append(m)
def quad(v,m):add(v,[(0,1,2,3)],m)
def box(c,u,v,w,m):
 c,u,v,w=map(np.array,(c,u,v,w))
 a=[(c+i*u+j*v+k*w).tolist() for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 add(a,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
def strip(a,b,h,w,depth,m):
 a,b=np.array(a),np.array(b);u=(b-a)/2; n=np.array([-u[1],u[0]])/np.linalg.norm(u)
 box(xyz((a+b)/2,h),[u[0],0,u[1]],[0,w/2,0],[n[0]*depth/2,0,n[1]*depth/2],m)
# Estimated single public doorway on southern core, not claimed as surveyed elevator position.
door=int(np.argmax(core[:,1]));door_indices={door,(door+1)%N}
# floor/ceiling ring, glass, sill, handrail, full-height mullions
paths=[];min_width=1e9
for i in range(N):
 j=(i+1)%N; a,b=outer[i],outer[j];c,d=core[i],core[j]
 n=(a-c)/np.linalg.norm(a-c); min_width=min(min_width,np.linalg.norm(a-c))
 quad([xyz(a,0),xyz(c,0),xyz(d,0),xyz(b,0)],0)
 quad([xyz(a,H),xyz(b,H),xyz(d,H),xyz(c,H)],1)
 quad([xyz(a,.22),xyz(b,.22),xyz(b,H-.08),xyz(a,H-.08)],4)
 strip(a,b,.105,.21,.29,5); strip(a,b,H-.05,.10,.10,3)
 strip(a-.28*n,b-.28*n,1.12,.055,.065,3)
 tangent=(b-a)/np.linalg.norm(b-a)
 box(xyz(a,H/2),[tangent[0]*.075,0,tangent[1]*.075],[0,H/2,0],[n[0]*.105,0,n[1]*.105],2)
 box(xyz(a-.118*n,H/2),[tangent[0]*.035,0,tangent[1]*.035],[0,H/2,0],[n[0]*.018,0,n[1]*.018],3)
 if i not in door_indices:strip(c,d,H/2,H,.16,6)
 if i%2==0:
  e=(a+b+c+d)/4
  box(xyz(e,H-.035),[.12,0,0],[0,.015,0],[0,0,.12],7)
  box(xyz(e,H-.055),[.078,0,0],[0,.008,0],[0,0,.078],8)
 # unobstructed centerline for actual circular walking; nothing added on this line
 paths.append(xyz((a+c)/2,1.65))
# Lobby recess connects beyond both missing wall segments. It is explicitly schematic only.
a=core[door];b=core[(door+2)%N];mid=(a+b)/2
dirin=-mid/np.linalg.norm(mid); left=a+dirin*2.8;right=b+dirin*2.8
quad([xyz(a,0),xyz(left,0),xyz(right,0),xyz(b,0)],0)
quad([xyz(a,H),xyz(b,H),xyz(right,H),xyz(left,H)],1)
strip(a,left,H/2,H,.14,6);strip(b,right,H/2,H,.14,6)
# Back elevator facade includes 1.4m closed steel doors; no shaft/vertical access built.
B=(left+right)/2;tangent=(right-left)/np.linalg.norm(right-left)
for off,ww,m in [(-.355,.69,9),(.355,.69,9)]:
 box(xyz(B+tangent*off,1.15),[tangent[0]*ww/2,0,tangent[1]*ww/2],[0,1.15,0],[dirin[0]*.06,0,dirin[1]*.06],m)
strip(left,B-.72*tangent,H/2,H,.16,6);strip(B+.72*tangent,right,H/2,H,.16,6)
strip(B-.72*tangent,B+.72*tangent,(H+2.3)/2,H-2.3,.16,6)
# Geometry-only; per-pane material typed, not opaque proxy. Consumer must assign glass transmission.
verts=np.asarray(V,np.float32); faces=np.asarray(F,np.int32); mat=np.asarray(M,np.int16)
out=D/'shanghai-118f-mesh.npz'
np.savez_compressed(out,vertices=verts,triangles=faces,material_ids=mat)
norm=np.linalg.norm(np.cross(verts[faces[:,1]]-verts[faces[:,0]],verts[faces[:,2]]-verts[faces[:,0]]),axis=1)
assert np.isfinite(verts).all() and norm.min()>1e-7
assert area(outer)-area(core)>1000 and min_width>3 and len(paths)==N
audit=dict(status='approximate geometry-only candidate; not photogrammetric or accepted playable',
 coordinateFrame='existing originWGS84; x east, y up, z south',originWGS84=o,
 mapWay='https://www.openstreetmap.org/way/165792123', mapLicense='ODbL 1.0',
 centerXZ=C.tolist(), baseGradeY=grade, deckNominalHeightAboveGradeM=546., deckY=Y,
 outerAreaM2=area(outer), ringAreaM2=area(outer)-area(core), innerCoreAreaM2=area(core),
 mappedBaseAreaM2=area(p), estimatedLinearTaper=scale, estimatedTwistDegrees=107,
 referenceFitRadialRMSEM=float(np.sqrt(np.mean((X@coef-rr)**2))),
 windowCount=N, windowPitchM=L/N, perimeterM=L, ceilingHeightM=H, minRadialRingWidthM=min_width,
 vertexCount=len(V),triangleCount=len(F),minTriangleDoubleAreaM2=float(norm.min()),matNames=mats,
 perimeterXZ=(outer+C).tolist(),coreXZ=(core+C).tolist(),viewerEyePathXYZ=paths,
 estimatedElevatorLobby=dict(portalXYZ=xyz(mid,0),doorXYZ=xyz(B,0),status='schematic unverified core access only'),
 evidence=[{'source':'https://en.shanghaitower.com/news_1/7.html','supports':'118F at nominal 546m; contiguous triangular glazed ring, >1000m²; lift arrival'},
 {'source':'https://commons.wikimedia.org/wiki/File:Shanghai_Tower_Aussichtsplattform.jpg','credit':'O.S., CC BY-SA 4.0','supports':'full-height vertical glazed bays, metal mullions, sill, dark horizontal handrail, gray perforated ceiling, dark floor. No image pixels embedded.'},
 {'source':'https://www.gensler.com/uploads/document/242/file/Shanghai_Tower_Facade_Design_Process_11_10_2011.pdf','supports':'general taper/twist rounded-triangular design; exact 118F outline not known'}],
 limitations=['No 118F as-built plan or independent metric camera calibration; outline is regularized from OSM base building outline then estimated taper/rotation, not measured deck geometry.',
 'Glass bay pitch inferred from visual pane proportions and estimated story height; exact division count unknown.',
 'No verified elevator doorway location; schematic passage is not a verified visitor routing.',
 'No furnishings, actual window labels, optical viewer, or photographic texture embedded; current 2026 interior not verified.',
 'Existing elevated city mesh may include solid Shanghai Tower proxy which must be excluded from viewing deck or replaced before rendering; need proper tower outer and inner envelope continuity.',
 'Glazing must be rendered with transmission; no glass floors here. Candidate not enabled by default.',
 'No actual Blender or browser render performed.'])
json.dump(audit,open(D/'shanghai-118f-public.json','w'),indent=2)
print({k:audit[k] for k in ('centerXZ','deckY','outerAreaM2','ringAreaM2','windowCount','windowPitchM','minRadialRingWidthM','triangleCount','minTriangleDoubleAreaM2')})
