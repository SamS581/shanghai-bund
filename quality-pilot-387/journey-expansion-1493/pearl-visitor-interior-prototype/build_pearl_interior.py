"""Approximate, photo-informed public interior candidate. Not a surveyed route.
Generate only original geometry; existing exterior remains independent.
Run python quality-pilot-387/journey-expansion-1493/pearl-visitor-interior-prototype/build_pearl_interior.py.
"""
from pathlib import Path
import json, math
import numpy as np
D=Path(__file__).resolve().parent; P=D.parent
J=json.loads((P/'pearl-tower-physical-1546/pearl-tower-1546-public.json').read_text())
C=np.array(J['axisXZ']); G=J['baseYAssumed']
mats=[
 dict(name='polished gray stone',rgb=[.32,.34,.35],roughness=.30,metallic=0),
 dict(name='off-white curved soffit',rgb=[.68,.70,.67],roughness=.62,metallic=0),
 dict(name='stainless steel trim',rgb=[.50,.54,.55],roughness=.25,metallic=.8),
 dict(name='charcoal handrail',rgb=[.07,.08,.08],roughness=.35,metallic=.55),
 dict(name='clear slight green glass',rgb=[.90,.96,.94],roughness=.06,transmission=1,ior=1.46,metallic=0),
 dict(name='turquoise frosted column cladding (2013 appearance)',rgb=[.16,.54,.47],roughness=.4,emission=[.05,.23,.13],metallic=0),
 dict(name='pale ochre wall',rgb=[.52,.45,.32],roughness=.72,metallic=0),
 dict(name='muted recessed light trim',rgb=[.12,.13,.12],roughness=.42,metallic=.5),
 dict(name='light diffuser',rgb=[.92,.90,.83],roughness=.35,emission=[2.5,2.4,2.1],metallic=0),
 dict(name='stone joint',rgb=[.20,.21,.22],roughness=.7,metallic=0),
 dict(name='soft gray geodesic interior frame',rgb=[.43,.45,.44],roughness=.44,metallic=.65),
 dict(name='neutral approximate elevator wall',rgb=[.41,.42,.43],roughness=.48,metallic=.4),
 dict(name='brushed steel door',rgb=[.48,.50,.50],roughness=.32,metallic=.78),
 dict(name='dark rubber door sill',rgb=[.035,.04,.04],roughness=.8,metallic=0),
]
V=[];F=[];M=[];Q=[];group=0
def xyz(x,y,z): return np.array([C[0]+x,G+y,C[1]+z])
def add(v,f,m):
 k=len(V);V.extend(v)
 for q in f:
  for i in range(1,len(q)-1):
   F.append((k+q[0],k+q[i],k+q[i+1]));M.append(m);Q.append(group)
def quad(p,m):add(p,[(0,1,2,3)],m)
def box(c,u,v,w,m):
 c,u,v,w=map(np.asarray,(c,u,v,w))
 p=[c+i*u+j*v+k*w for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 add(p,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
def cyl(a,b,r,m,n=16,caps=True):
 a,b=np.asarray(a),np.asarray(b);d=b-a;d/=np.linalg.norm(d)
 u=np.cross(d,[1.,0,0] if abs(d[0])<.8 else [0,1.,0]);u/=np.linalg.norm(u);w=np.cross(d,u)
 t=np.arange(n)*2*np.pi/n; ring=r*(np.cos(t)[:,None]*u+np.sin(t)[:,None]*w)
 p=np.r_[a+ring,b+ring];f=[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)]
 if caps:f.extend([tuple(range(n-1,-1,-1)),tuple(range(n,2*n))])
 add(p,f,m)
def ringpt(r,t,h,x=0,z=0):return xyz(x+r*np.cos(t),h,z+r*np.sin(t))
def ann(t0,t1,ri,ro,h,m,t2=None,x=0,z=0):
 quad([ringpt(ri,t0,h,x,z),ringpt(ro,t0,h,x,z),ringpt(ro,t1,h,x,z),ringpt(ri,t1,h,x,z)],m)
def panel(r,t0,t1,h0,h1,m,x=0,z=0):
 quad([ringpt(r,t0,h0,x,z),ringpt(r,t1,h0,x,z),ringpt(r,t1,h1,x,z),ringpt(r,t0,h1,x,z)],m)
def roll(r,t0,t1,h,m,thick=.03,x=0,z=0):
 cyl(ringpt(r,t0,h,x,z),ringpt(r,t1,h,x,z),thick,m,n=8)
def save():
 v=np.array(V,'f4');f=np.array(F,'i4');m=np.array(M,'i2');q=np.array(Q,'i2')
 area=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
 assert np.isfinite(v).all() and np.isfinite(area).all() and area.min()>1e-7
 np.savez_compressed(D/'pearl-visitor-interior-mesh.npz',vertices=v,triangles=f,material_ids=m,group_ids=q)
 return v,f,m,q,area
# 2013 lobby image shows giant glazed green-clad cylinder, curved two-level
# gallery, dark glass handrail, planter edge and curved soffit. Only a local
# interior subsection: NOT the whole lobby or verified public entry.
# Candidate cylinder centered at one of the three mapped shaft centers.
group=0; sx,sz=-5.57826432,-7.16889837
N=72; A=np.arange(N+1)*2*np.pi/N
for i in range(N):
 a,b=A[i:i+2]
 panel(4.65,a,b,0,7.5,5,sx,sz)
 for h in [0.16,1.9,3.75,5.6,7.5]:roll(4.66,a,b,h,2,.018,sx,sz)
 cyl(ringpt(4.66,a,.16,sx,sz),ringpt(4.66,a,7.5,sx,sz),.018,2,8)
 # 100-degree atrium wedge with open views into unmodeled lobby.
 if not (0<=a<math.radians(100)):continue
 ann(a,b,4.68,14.5,0,0,x=sx,z=sz)
 ann(a,b,9.6,14.5,4.0,0,x=sx,z=sz)
 ann(a,b,9.6,14.5,3.68,1,x=sx,z=sz)
 panel(9.6,a,b,3.68,4,6,sx,sz)
 panel(9.72,a,b,4.06,5.04,4,sx,sz)
 roll(9.72,a,b,5.1,3,.038,sx,sz)
 cyl(ringpt(9.72,a,4,sx,sz),ringpt(9.72,a,5.1,sx,sz),.024,2,8)
 ann(a,b,4.65,14.5,7.45,1,x=sx,z=sz)
 for r in [6.1,8.1,11.5,13.5]:roll(r,a,b,.012,9,.009,sx,sz)
 # white inset rectangles/elliptical roof light implied by reference, not measured
 if i%3==0:
  p=ringpt(12,(a+b)/2,7.40,sx,sz)
  box(p,[.62,0,0],[0,.035,0],[0,0,.35],8)
# 263 m annulus: tall vertical glazing, diagonal tubes alternating slope,
# broad dark handrail, elevated glazed perimeter ledge, gray stone, recessed lights.
# Floor inside 45m sphere section; provisional radial extent from sphere shape.
group=1; N=96; A=np.arange(N+1)*2*np.pi/N
ri,ro=12.,20.0; h=263.; H=3.30
# West-sector void for schematic stair. No actual doorway or stair azimuth known.
cut0,cut1=46,50
for i in range(N):
 a,b=A[i:i+2]
 if not(cut0<=i<cut1):ann(a,b,ri,ro,h,0)
 ann(a,b,ri,ro,h+H,1)
 panel(ro,a,b,h+.30,h+H-.25,4)
 panel(ro,a,b,h,h+.30,3)
 panel(ro,a,b,h+H-.25,h+H,1)
 if i%2==0:
  cyl(ringpt(ro,a,h+.30),ringpt(ro,a,h+H-.25),.035,2,8)
  p=ringpt(16,(a+b)/2,h+H-.04)
  box(p,[.13,0,0],[0,.022,0],[0,0,.13],8)
 if i%4==0:
  # Photo-backed alternating diagonal profile, exact azimuth and tube spacing estimated.
  t0,t1=(a,A[min(i+4,N)]) if (i//4)%2==0 else (A[min(i+4,N)],a)
  cyl(ringpt(19.92,t0,h+.15),ringpt(19.92,t1,h+H-.07),.18,10,16)
 if not(cut0<=i<cut1):
  roll(18.83,a,b,h+1.08,3,.055)
  ann(a,b,19.1,ro,h+.25,4)
  panel(19.1,a,b,h,h+.25,3)
  cyl(ringpt(18.83,a,h+.05),ringpt(18.83,a,h+1.08),.025,2,8)
 # Core wall omit west entry cut and provisional eastern lobby door.
 if i not in (95,0,1) and not(cut0<=i<cut1):panel(ri,a,b,h,h+H,11)
# west cut has open side. Schematic stair runs tangent-free straight westward,
# 22 risers, 6.6m run; no claim actual connection is a stair.
group=2
n=22; run=6.6; riser=4/n; width=2.1; dx=run/n
# top landing at r=12, clear floor to upper ring west opening via neighboring annulus
box(xyz(-11.6,262.9,0),[.4,0,0],[0,.1,0],[0,0,width/2],0)
for i in range(n):
 x=-12-(i+.5)*dx; top=263-(i+1)*riser
 box(xyz(x,top-.13,0),[dx/2,0,0],[0,.13,0],[0,0,width/2],0)
 for s in [-1,1]:
  p=xyz(x,top,s*(width/2-.04));cyl(p,p+[0,1.05,0],.024,2,8)
for s in [-1,1]:
 cyl(xyz(-12,264.05,s*(width/2-.04)),xyz(-18.6,260.05,s*(width/2-.04)),.035,3,12)
# lower landing to EXISTING corrected 259m glass deck opaque inner edge r21.65.
box(xyz(-20.125,258.88,0),[1.525,0,0],[0,.12,0],[0,0,width/2],0)
for s in [-1,1]:
 cyl(xyz(-18.6,260.05,s*(width/2-.04)),xyz(-21.65,260.05,s*(width/2-.04)),.035,3,12)
# Upper landing join from r12 to r~14 at cut's lateral edge. Floor strip at z=+1.25
# stays outside the stairs, measures 1.2 m passage to ring.
box(xyz(-13.,262.9,1.65),[1.,0,0],[0,.1,0],[0,0,.60],0)
# Elevator cabin as isolated local movable geometry (not verified high-speed car layout).
# Origin in local lift coordinates for export at upper deck eastern core; no external shaft.
# Closed/parked state door split; thin physical panels, roof lights, floor and handrails.
group=3; x=10.4; z=0.; y=263.; L=2.8; W=2.7; EH=2.5
box(xyz(x,y-.06,z),[L/2,0,0],[0,.06,0],[0,0,W/2],0)
box(xyz(x,y+EH+.04,z),[L/2,0,0],[0,.04,0],[0,0,W/2],1)
for s in [-1,1]:
 box(xyz(x,y+EH/2,z+s*W/2),[L/2,0,0],[0,EH/2,0],[0,0,.045],11)
 cyl(xyz(x-L/2+.2,y+1.03,z+s*(W/2-.10)),xyz(x+L/2-.2,y+1.03,z+s*(W/2-.10)),.035,2,12)
box(xyz(x-L/2,y+EH/2,z),[.045,0,0],[0,EH/2,0],[0,0,W/2],11)
for s in [-1,1]:
 box(xyz(x+L/2,y+1.1,z+s*.44),[.045,0,0],[0,1.1,0],[0,0,.435],12)
 box(xyz(x+L/2,y+EH/2,z+s*1.11),[.045,0,0],[0,EH/2,0],[0,0,.25],11)
box(xyz(x+L/2,y+2.35,z),[.045,0,0],[0,.15,0],[0,0,.88],11)
for s in [-1,1]:
 box(xyz(x,y+EH-.02,z+s*.65),[.9,0,0],[0,.02,0],[0,0,.16],8)
box(xyz(x+L/2-.06,y+1.28,z+1.04),[.025,0,0],[0,.31,0],[0,0,.08],7)
v,f,m,q,area=save()
paths=[xyz(-12,263,0).tolist()]+[xyz(-12-(i+.5)*dx,263-(i+1)*riser,0).tolist() for i in range(n)]+[xyz(-18.6,259,0).tolist(),xyz(-21.65,259,0).tolist()]
assert abs(paths[0][1]-paths[-1][1]-4)<1e-8
assert np.max(np.abs(np.diff(np.array(paths)[1:n+1,1])))<.19
assert np.all(np.diff(np.array(paths)[:,0])<=0)
assert G+259==J['galleryFloorY']
audit=dict(status='isolated physical geometry candidate; not a verified layout or playable connection',
  coordinateFrame='mesh1546 world x east/y up/z south',axisXZ=C.tolist(),baseGradeY=G,
  levels={'publicLobbyNominalY':G,'mainDeck263Y':G+263,'glassDeck259Y':G+259},
  exactModelInputs=['axisXZ and assumed baseY from pearl-tower-1546-public.json','published nominal observation elevations 263 and 259m'],
  groups={'0':'2013 lobby subsection only; estimated 4.65m cladding radius/7.5m height, mapped shaft position based on 1546 OSM fit; historical visual appearance only',
  '1':'263m candidate annular viewing room; radius 12–20m, height 3.30m estimated; diagonal tubes, green glass edges, raised ledge and dark rail based on north-facing 2019 photo',
  '2':'schematic 4m descent; exact stair/lift and azimuth unknown, no functional access claim',
  '3':'schematic closed high-speed elevator cabin; movable separate geometry; cabin type/layout not surveyed, not claimed transparent'},
  materialNames=mats,counts={'vertices':len(v),'triangles':len(f),'minimumTriangleDoubleAreaM2':float(area.min()),'perGroupTriangles':{str(i):int(np.sum(q==i)) for i in range(4)}},
  stair={'riserCount':n,'riserM':riser,'treadM':dx,'nominalWidthM':width,'floorWaypointsXYZ':paths,'galleryJoinRadiusM':21.65,'elevationContinuityM':float(G+259-J['galleryFloorY'])},
  elevator={'estimatedPlatformHeightM':EH,'doorClearWidthM':1.76,'closedState':True,'worldFloorCenter':xyz(x,y,z).tolist(),'speedPublicHighSpeedMps':7,'idealTravelSeconds263mIgnoringAcceleration':263/7,'source':'https://english.shanghai.gov.cn/en-Editor%27sPick-StudyinShanghai/20250902/fd45b0ef25eb4ab5aae444338cc83225.html'},
  evidence=[{'url':'https://commons.wikimedia.org/wiki/File:Lobby_of_Oriental_Pearl_Tower,_Shanghai.jpg','credit':'Daniel Case, CC BY-SA3.0','observed':'curved turquoise cylindrical cladding, multi-tier atrium, glass rail, dark rail top, curved soffit and recessed lights; 2013 not current'},
  {'url':'https://commons.wikimedia.org/wiki/File:Oriental_pearl_tower,_Shanghai._Sightseeing_Floor.jpg','credit':'Giuss DL, CC BY-SA4.0','observed':'2019 north compass glazing label, sloping steel tubes, clear vertical windows with narrow green joins, gray floor, raised perimeter ledge and dark rail'},
  {'url':'https://www.meet-in-shanghai.net/en/pudong-new-area/the-oriental-pearl-tv-tower-341119/','observed':'public 263m deck, 259m transparent gallery, optional other levels; not an as-built plan'},
  {'url':'https://www.wittur.com/en/news/news/oriental-pearl-tower-travelling-in-a-modernized-icon.aspx','observed':'separate round panoramic glass elevator exists; no image bytes embedded; do not infer high-speed car is glass'}],
  blockers=['1546 shell and solid concrete shafts can occlude the proposed interior and door; no outdoor geometry altered. Need localized shell and slab openings validated against actual plans before integration.',
  '263m interior photo has no metric camera calibration; window counts, core, height and path are approximated.',
  'Current lobby fittings and security/entrance are unknown; isolated subsection cannot be joined to outside or museum.',
  '263 to 259 public floor connection specifically not verified; stair is an engineering layout surrogate only and must not activate in released visitor route until evidence.',
  'No elevator shaft, door animation, interior signage, security routing or glass floor mesh included. Do not claim walkability from sample path checks alone.',
  'No source photo pixels embedded; no real render or human-scale collision simulation tested.'])
(D/'pearl-visitor-interior-public.json').write_text(json.dumps(audit,indent=2))
print(audit['counts'],audit['levels'],audit['stair']['elevationContinuityM'])
