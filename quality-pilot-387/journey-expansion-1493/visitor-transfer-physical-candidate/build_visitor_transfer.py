"""Source-informed independent visitor transfer test geometry.
Known: 0-to-90m central round transparent elevator, 2.5m/s; public landing
hall at nominal 90m. No as-built cabin/hall measurements or verified current
ticket routing. This is an explicitly provisional original physical asset,
not a surveyed interior. Previous shared scene is never modified.
"""
from pathlib import Path
import json, math, hashlib, xml.etree.ElementTree as ET, sys
import numpy as np
D=Path(__file__).resolve().parent; J=D.parent
T=json.loads((J/'pearl-tower-physical-1546/pearl-tower-1546-public.json').read_text())
C=np.array(T['axisXZ']); G=float(T['baseYAssumed']); L=(0.,90.)
M=[
dict(name='slightly tinted panoramic glass',rgb=[.88,.95,.94],roughness=.05,metallic=0.,transmission=1.,ior=1.48),
dict(name='satin stainless frame',rgb=[.48,.52,.53],roughness=.25,metallic=.74),
dict(name='estimated charcoal terrazzo cabin flooring',rgb=[.17,.18,.18],roughness=.45,metallic=0.),
dict(name='estimated warm gray transfer hall stone',rgb=[.40,.39,.37],roughness=.45,metallic=0.),
dict(name='satin ceiling aluminum',rgb=[.62,.64,.64],roughness=.33,metallic=.38),
dict(name='neutral translucent linear diffuser',rgb=[.92,.93,.88],roughness=.25,metallic=0.,emission=[2.4,2.5,2.2]),
dict(name='black rubber seals and divider joints',rgb=[.035,.04,.04],roughness=.64,metallic=0.),
dict(name='hypothetical neutral pale hall wall',rgb=[.68,.68,.62],roughness=.60,metallic=0.),
dict(name='estimated metal elevator doors',rgb=[.39,.43,.44],roughness=.30,metallic=.72),
dict(name='hypothetical fascia sign blank',rgb=[.06,.065,.07],roughness=.43,metallic=0.)]
# Coordinate frame follows existing mesh; x east/y up/z south.
V=[];F=[];MI=[];GR=[];group=0
# Optional fixed hall panels; no claim regarding actual wall or entrance azimuth.
def pos(x,h,z):return np.array([C[0]+x,G+h,C[1]+z],dtype='f8')
def radial(r,t,h):return pos(r*np.cos(t),h,r*np.sin(t))
def add(v,f,m):
 k=len(V);V.extend(v)
 for face in f:
  for i in range(1,len(face)-1):F.append((k+face[0],k+face[i],k+face[i+1]));MI.append(m);GR.append(group)
def quad(v,m):add(v,[(0,1,2,3)],m)
def box(c,u,v,w,m):
 c,u,v,w=map(np.asarray,(c,u,v,w));p=[c+i*u+j*v+k*w for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 add(p,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
def cyl(a,b,r,m,n=12):
 a,b=np.array(a),np.array(b);d=b-a;d/=np.linalg.norm(d);u=np.cross(d,[1,0,0] if abs(d[0])<.8 else [0,1,0]);u/=np.linalg.norm(u);w=np.cross(d,u);t=np.arange(n)*2*np.pi/n
 q=r*(np.cos(t)[:,None]*u+np.sin(t)[:,None]*w)
 add(np.r_[a+q,b+q],[(i,(i+1)%n,(i+1)%n+n,i+n)for i in range(n)]+[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))],m)
def arc(r,a,b,h,m,thick=.025,n=12):
 for t,s in zip(np.linspace(a,b,n+1)[:-1],np.linspace(a,b,n+1)[1:]):
  cyl(radial(r,t,h),radial(r,s,h),thick,m,n=8)
def ring_panel(r,a,b,h0,h1,m):
 quad([radial(r,a,h0),radial(r,b,h0),radial(r,b,h1),radial(r,a,h1)],m)
def radial_panel(ri,ro,a,b,h,m):
 quad([radial(ri,a,h),radial(ro,a,h),radial(ro,b,h),radial(ri,b,h)],m)
def disk(r,h,d,m,n=96):
 # Closed disk cylinder with proper center triangles, no degenerate fan.
 v=[pos(0,h,0),pos(0,h-d,0)]+[radial(r,t,h)for t in np.arange(n)*2*np.pi/n]+[radial(r,t,h-d)for t in np.arange(n)*2*np.pi/n]
 ff=[]
 for i in range(n):
  j=(i+1)%n;ff.extend([(0,2+i,2+j),(1,2+n+j,2+n+i),(2+i,2+n+i,2+n+j,2+j)])
 add(v,ff,m)

# Car is at local base world grade. Group 0 moves with car, 1/2 leaves also
# move with it. Rounding door azimuth chosen eastward ONLY for isolated test.
# Actual door bearings and cabin radius are not measured.
compact="--compact" in sys.argv
suffix="-compact" if compact else ""
R=2.14 if compact else 2.64;railR=R+.12 if compact else 2.90;H=2.76;alpha=math.asin(.91/R);N=72
group=0;disk(R,0.,.14,2);disk(R,H+.15,.14,4)
# Surround: split angular grid including exact doorway; avoid accidental gap.
angles=np.linspace(alpha,2*np.pi-alpha,N+1)
for i,(a,b) in enumerate(zip(angles[:-1],angles[1:])):
 ring_panel(R,a,b,.14,H-.18,0)
 radial_panel(R-.035,R+.045,a,b,.12,1)
 ring_panel(R,a,b,0,.14,1);ring_panel(R,a,b,H-.18,H+.01,1)
 if i%6==0:
  cyl(radial(R,a,.14),radial(R,a,H-.18),.028,1,10)
  cyl(radial(R-.16,a,.97),radial(R-.16,a,.80),.018,1,8)
 cyl(radial(R-.16,a,.98),radial(R-.16,b,.98),.029,1,8)
# Header, threshold and two jambs, doorway clear when door leaves rotate open.
for a,b in zip(np.linspace(-alpha,alpha,17)[:-1],np.linspace(-alpha,alpha,17)[1:]):
 ring_panel(R,a,b,2.25,H+.01,1);radial_panel(R-.06,R+.06,a,b,.005,1)
for t in (-alpha,alpha):
 cyl(radial(R,t,.015),radial(R,t,2.25),.035,1,12)
# Circular glass car ceiling with gently curved lights; no manufacturer logo.
arc(1.92,0,2*np.pi,H-.035,5,.032,48)
arc(.73,0,2*np.pi,H-.035,5,.028,32)
# Controls placeholder at wall adjacent to jamb, no claimed actual display.
p=.48;a=-alpha-.13
rv=np.array([np.cos(a),0,np.sin(a)]);tv=np.array([-np.sin(a),0,np.cos(a)])
box(radial(R-.10,a,1.31),rv*.045,[0,.25,0],tv*.09,9)
# Three slim rail anchors outside car; exact projection and dimensions inferred.
# Separate from travelling car; no solid shaft tube (source is glass).
group=3
for a in [np.pi/3,np.pi,5*np.pi/3]:
 rv=np.array([np.cos(a),0,np.sin(a)]);tv=np.array([-np.sin(a),0,np.cos(a)])
 box(radial(railR,a,45.),rv*.04,[0,45.,0],tv*.032,1)
 for h in np.arange(1,90,4.):
  box(radial(railR-.02 if compact else 3.02,a,h),rv*(.055 if compact else .16),[0,.035,0],tv*.045,1)
# Door leaves: both glass, separate groups rotation opens center. Angle shifts
# are strictly prototype control parameters, not equipment engineering.
def doors(r,height,groupl,groupr,span,material=0):
 global group
 for sign,gg in [(-1,groupl),(1,groupr)]:
  group=gg
  t0,t1=( -span,-.005) if sign<0 else (.005,span)
  ar=np.linspace(t0,t1,12+1)
  for a,b in zip(ar[:-1],ar[1:]):
   ring_panel(r,a,b,height+.045,height+2.21,material)
   ring_panel(r,a,b,height+.02,height+.085,1)
   ring_panel(r,a,b,height+2.15,height+2.25,1)
  for t in [t0,t1]:
   cyl(radial(r,t,height+.04),radial(r,t,height+2.21),.025,1,10)
doors(R+.004,0.,1,2,alpha)
# Landing test geometry, floor top matches nominal stop. A narrow curved
# egress sector continues from the car only at aligned stops; shaft well
# outside the prototype passage is NOT fabricated as walkable.
landingR=R+.06
deltaDoor=math.asin(.91/landingR)
for k,h in enumerate(L):
 group=4 if k==0 else 7
 a0=.72;N=48;aarr=np.linspace(-a0,a0,N+1)
 # Use 2.7→4.6m radial fan, continues to broad local hall box. The end
 # fan extends 4.6*cos(.72)=3.46m; rectangle begins x=3.4 for continuity.
 for a,b in zip(aarr[:-1],aarr[1:]):
  radial_panel(landingR,4.6,a,b,h,3)
  radial_panel(landingR,4.6,a,b,h+3.15,4)
  ring_panel(landingR,a,b,h+2.25,h+3.15,1)
  # Door clearance opening, remainder protective curved glass.
  if b<=-deltaDoor or a>=deltaDoor: ring_panel(landingR,a,b,h+.10,h+2.25,0)
 # Exactly split landing jambs at door angles.
 for a,b in [(-.72,-deltaDoor),(deltaDoor,.72)]:
  cyl(radial(landingR,b if b<0 else a,h+.01),radial(landingR,b if b<0 else a,h+2.25),.04,1,12)
 # Annular floor and hall floor intentionally overlap by a negligible
 # vertical delta: prototype ray auditing will use car and hall surfaces
 # independently. Top plane at the same stop is physical.
 box(pos(7.2,h-.12,-.0),[3.80,0,0],[0,.119,0],[0,0,3.25],3)
 # extend hall slab up to centered hypothetical outgoing lift doorway
 box(pos(7.2,h+3.19,0),[3.80,0,0],[0,.04,0],[0,0,3.25],4)
 for s in [-1,1]:
  box(pos(7.2,h+1.57,s*3.22),[3.80,0,0],[0,1.57,0],[0,0,.035],7)
  # metal baseboard and linear lights
  box(pos(7.2,h+.07,s*3.18),[3.80,0,0],[0,.07,0],[0,0,.015],1)
  box(pos(7.2,h+3.12,s*1.55),[3.58,0,0],[0,.018,0],[0,0,.042],5)
 # schematic lift bank only in 90m vestibule; portal not claimed actual.
 if k:
  for s in [-1,1]:
   box(pos(10.96,h+1.55,s*2.1),[.05,0,0],[0,1.55,0],[0,0,1.15],7)
   box(pos(10.92,h+1.14,s*.46),[.045,0,0],[0,1.12,0],[0,0,.445],8)
  box(pos(10.95,h+2.71,0),[.05,0,0],[0,.44,0],[0,0,.97],7)
  box(pos(10.88,h+2.45,0),[.028,0,0],[0,.075,0],[0,0,.45],9)
 doors(landingR,h,5 if k==0 else 8,6 if k==0 else 9,deltaDoor)
# No roof/clearance claim for moving car in lower ball; identify intrusions
# geometrically against the retained exterior (no removals).
v=np.array(V,'f8');f=np.array(F,'i4');m=np.array(MI,'i2');gr=np.array(GR,'i2')
assert np.isfinite(v).all()
a2=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
assert np.isfinite(a2).all() and np.min(a2)>1e-9
vf=v.astype('f4')
a3=np.linalg.norm(np.cross(vf[f[:,1]]-vf[f[:,0]],vf[f[:,2]]-vf[f[:,0]]),axis=1)
assert a3.min()>1e-8
np.savez_compressed(D/f'pearl-transfer{suffix}-mesh.npz',vertices=vf,triangles=f,material_ids=m,group_ids=gr)
# Independent candidate kinematics. Ease endpoints with 2s ramp to nominal
# manufacturer velocity; expected duration distance/v + ramp. No measured
# acceleration profile. Door leaves rotate around tower axis, not translating
# through walls. For closed travel only.
speed=2.5;ramp=2.;trip=90/speed+ramp;time=np.linspace(0,trip,153)
height=np.where(time<ramp,.5*speed*time*time/ramp,np.where(time>trip-ramp,90-.5*speed*(trip-time)**2/ramp,speed*(time-ramp/2)))
assert np.all(np.diff(height)>=0) and height[0]==0 and abs(height[-1]-90)<1e-7
assert np.max(np.diff(height)/np.diff(time))<=speed+1e-8
np.savez_compressed(D/f'pearl-transfer{suffix}-motion.npz',timeS=time,worldFloorY=G+height,carOffsetY=height)
# Analytic center walk sample only: ignore inherited scene, check aligned car
# and hall floor envelope / open doorway chord. Candidate path is not factual.
walk=np.linspace(0,10.,201);lateral=np.array([-.35,0,.35]);samples=np.array([pos(x,90,z)for x in walk for z in lateral])
rad=np.linalg.norm(samples[:,[0,2]]-C,axis=1)
floor=(rad<=R+1e-8)|((rad>=landingR-1e-8)&(rad<=4.6+1e-8)&(abs(np.arctan2(samples[:,2]-C[1],samples[:,0]-C[0]))<=.72+1e-8))|((samples[:,0]-C[0]>=3.4)&(samples[:,0]-C[0]<=11.)&(abs(samples[:,2]-C[1])<=3.25))
# Gap between wheel/cabin and landing sill is 6cm. Report actual numerical
# absence; avoid treating it as continuous safe path.
gap=(~floor)&(rad>R)&(rad<landingR)
assert np.all(floor|gap)
# Compute original concrete material cross-section close to center at each
# sampled vertical level. This geometric warning does not determine sky visibility
# or inside/outside; any near-center cross section should be checked in Blender.
A=np.load(J/'pearl-tower-physical-1546/pearl-tower-1546-mesh.npz')
tri=A['V'][A['F'][A['M']==0]].astype('f8')
mins=[];conflicts=[]
for h in np.arange(0,93.,1.):
 plane=h+G; q=tri[(tri[:,:,1].min(1)<=plane)&(tri[:,:,1].max(1)>=plane)]
 # closest point on any plane intersection edge and joining segment.
 best=1.e9
 for face in q:
  cuts=[]
  for i in range(4):
   a,b=face[i],face[(i+1)%4];da=a[1]-plane;db=b[1]-plane
   if abs(da)<1e-7:cuts.append(a[[0,2]]-C)
   if da*db<0:cuts.append((a+(b-a)*da/(da-db))[[0,2]]-C)
  for i,a in enumerate(cuts):
   best=min(best,float(np.linalg.norm(a)))
   for b in cuts[:i]:
    delta=b-a;t=np.clip(-a@delta/max(delta@delta,1e-12),0,1);best=min(best,float(np.linalg.norm(a+t*delta)))
 mins.append([float(h),None if best>1e8 else best])
 if best<R+.08:conflicts.append(float(h))
# Key source facts (not copied photographs).
sources=[
 {'url':'https://www.otis.com/en-KW/our-company/global-projects/project-showcase/oriental-pearl-tower','type':'elevator manufacturer','facts':['circular glass visitor car reaches 90m Space City','nominal speed 2.5m/s','multiple double-deck elevators exist separately']},
 {'url':'https://www.wittur.com/en/news/news/oriental-pearl-tower-travelling-in-a-modernized-icon.aspx','type':'door manufacturer 2016','facts':['ground→90m hall','full-glass round panoramic lift','curved LUNA doors retrofitted','two car and two 90m landing door sets replaced; arrangement not stated']},
 {'url':'https://2chudousoukai.jp/mimura/sono04.pdf#page=13','type':'historical visitor diagram, reference only','facts':['three-rail circular transparent elevator centrally between three structural columns; no metric car size']},
 {'url':'https://travel.sina.com.cn/china/2008-08-05/175212432.shtml','type':'historical secondary visitor report','facts':['separate 7m/s path reported from +4.2m ticket hall directly to 263m, historical not current','central suspended panoramic elevator different from high-speed cars']},
 {'url':'https://www.meet-in-shanghai.net/cn/pudong-new-area/shanghai-oriental-pearl-radio-and-television-tower-248684/','type':'city visitor authority','facts':['public 90m outdoor platform, 263m main and 259m glass annulus']},
 {'url':'https://www.thepaper.cn/newsDetail_forward_31047451','type':'quoted tower operator June 2025','facts':['259m floor uses three tempered glass layers']},
 {'url':'https://commons.wikimedia.org/wiki/File:At_the_Oriental_Pearl_Tower_(3569039014).jpg','type':'licensed image','credit':'Nancy Pelosi, CC BY 2.0, photo dated May 24 2009, 2784×1848, Flickr review','facts':['archive appearance of 259 glass beside speckled stone inner walkway, gray paneled soffit and metal jambs; not reused here']},
 {'url':'https://commons.wikimedia.org/wiki/File:In_the_Pearl_TV_tower,_Shanghai_(1647223).jpg','type':'licensed image','credit':'Robbie Sproule, CC BY 2.0, photo dated February 14 2004, 1024×768, Flickr review','facts':['historical enclosed deck cross braces, continuous dark rail, direction labels; not used for 90m hall']},
]
groups={'0':'moving round glass cabin without doors','1':'moving car negative-angle curved closed leaf (open rotation -alpha)','2':'moving car positive-angle curved closed leaf (open rotation +alpha)','3':'three schematic freestanding guide rails, fixed, non-survey geometry','4':'ground candidate landing and neutral corridor','5':'ground negative-angle landing leaf','6':'ground positive-angle landing leaf','7':'90m candidate transfer hall and closed optional onward elevator','8':'90m negative-angle landing leaf','9':'90m positive-angle landing leaf'}
rep=dict(status='source-constrained type and height; original provisional mesh; not rendered/integrated or surveyed',compactGeometryVariant=compact,compactChoiceReason='Smaller 2.14m radius inferred solely to fit provisional exterior middle-height envelope, NOT measured cabin size; terminal overlap remains.' if compact else 'Broader assumed 2.64m radius candidate for visual comparison, not measured.',axisXZ=C.tolist(),baseGradeY=G,coordinateFrame='project 1546: x east/y up/z south',levels={'groundY':G,'transfer90Y':G+90,'main263Y':G+263,'glass259Y':G+259},sourceKnown=sources,groups=groups,materials=M,counts={'vertices':len(vf),'triangles':len(f),'minimumDoubleAreaM2':float(a3.min()),'groupTriangles':{str(i):int((gr==i).sum())for i in range(10)}},dimensionsEstimated={'carRadiusM':R,'carInteriorHeightM':H,'doorOpeningChordM':2*R*np.sin(alpha),'doorHeightM':2.21,'shaftRailsRadiusM':railR,'doorBearingDegFromEast':0,'landingThresholdGapM':landingR-R,'hallOuterWidthM':6.5,'hallCeilingM':3.15,'source':'All dimensions except nominal stop heights and quoted speed are inferred for this test.'},carMotion={'manufacturerRatedSpeedMps':speed,'nominalTravelHeightM':90,'constantSpeedLowerBoundSeconds':90/speed,'testMotionDurationS':trip,'inventedRampSeconds':ramp,'keyframeCount':len(time),'openLeafAngleRad':alpha,'boardingGate':'only aligned and stationary; doors open, passage checked in future actual integrated scene'},analyticFloor={'sampleCount':len(samples),'supportedByCandidate':int(floor.sum()),'thresholdGapSamples':int(gap.sum()),'warning':'Analytic 2D support test on inferred geometry only; no obstacle or safe access certification.'},originalConcreteCrossSection={'samplesYRelativeToGrade':mins,'centerProximityConflictHeightsM':conflicts,'testRadiusM':R+.08,'warning':'Plane intersects exterior retained concrete faces within candidate car radius at listed heights. Requires actual visual and localized aperture validation; no removed faces.'},limits=['90m hall floor arrangement, doorway azimuth, landing size, current ticket flow and exact circulation unknown. Neutral hallway not a reconstruction of current exhibit.','No proof of whether standard 2026 visitors take this lift up, down, or both; direct high-speed 263m route exists in historic sources. Treat 90m branch as optional, not all visits force a transfer.','Actual shaft architecture and clearance not verified; candidate conflicts not fixed. Do not place visitors until actual ray tests, physical collision and public access are established.','No licensed photo pixels, branding artwork, elevator engineering internals, or dated scene claim.'])
(D/f'pearl-transfer{suffix}-public.json').write_text(json.dumps(rep,indent=2))
print(rep['counts'],rep['analyticFloor'],len(conflicts),conflicts)
