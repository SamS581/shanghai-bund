"""Source-constrained physical static vessel and small dock visual proxy only.
Not a vessel identification, detailed survey, public access path, or selected scene.
Local geometry in established x-east/y-up/z-south project frame.
"""
import json,math,hashlib
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
evidence=json.load(open(P/'source-geometry-public.json'));q=evidence['vesselFeatures'];d=evidence['dockFeatures']
WATER=-10.44 # near-boat point estimate, not an independently surveyed absolute tide.
a=np.array([.366,0.,.931]);a/=np.linalg.norm(a);n=np.array([-a[2],0,a[0]])
heart=np.array(q['heart_center']['point']);O=heart-3.5*n;O[1]=0
def xyz(s,y,b):return O+s*a+b*n+np.array([0,y,0])
MATS=[
 ('marine_white',[.78,.80,.78],.45,.02,0),
 ('navy_waterline',[.024,.055,.115],.52,.06,0),
 ('marine_blue_trim',[.058,.21,.34],.44,.08,0),
 ('pale_teal_trim',[.22,.48,.50],.50,.06,0),
 ('dark_glass',[.035,.068,.076],.18,.10,0),
 ('window_frame',[.38,.41,.41],.30,.71,0),
 ('upper_deck_wood',[.36,.245,.15],.76,0,0),
 ('ship_stainless',[.58,.61,.59],.27,.80,0),
 ('amber_rail_light',[1.,.77,.30],.28,0,2.2),
 ('light_cabin_glass',[.58,.64,.43],.23,.05,0),
 ('roof_green',[.38,.50,.42],.38,.08,0),
 ('dark_blue_glass',[.019,.038,.05],.24,.05,0),
 ('red_ad_marker',[.56,.025,.037],.62,.02,0),
 ('red_flag',[.55,.017,.019],.75,0,0),
 ('rubber',[.035,.038,.04],.86,0,0),
 ('dock_gray',[.34,.39,.41],.76,.12,0),
 ('dock_maroon',[.24,.065,.047],.63,.25,0),
 ('dock_plank',[.30,.17,.11],.78,0,0),
 ('dock_white',[.76,.79,.78],.53,.08,0),
 ('dock_dark_box',[.045,.055,.056],.65,.1,0),
 ('warm_interior',[.85,.62,.34],.36,0,1.2),
 ('red_cylinders',[.57,.027,.025],.50,.05,0),
 ('hairline_joint',[.15,.15,.14],.85,0,0),
 ('red_flota',[.42,.075,.045],.67,.05,0),
]
class Mesh:
 def __init__(self):self.v=[];self.f=[];self.m=[];self.uv=[]
 def tri(self,p,m,uv=None):
  p=np.asarray(p,dtype=float)
  if np.linalg.norm(np.cross(p[1]-p[0],p[2]-p[0]))<1e-10:return
  i=len(self.v);self.v.extend(p);self.f.append([i,i+1,i+2]);self.m.append(m);self.uv.append([[0.,0.],[1.,0.],[1.,1.]] if uv is None else uv)
 def face(self,p,m):
  for i in range(1,len(p)-1):self.tri([p[0],p[i],p[i+1]],m)
 def box(self,s0,s1,y0,y1,b0,b1,m):
  v=[xyz(s,y,b)for s,y,b in [(s0,y0,b0),(s1,y0,b0),(s1,y1,b0),(s0,y1,b0),(s0,y0,b1),(s1,y0,b1),(s1,y1,b1),(s0,y1,b1)]]
  for f in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:self.face([v[i]for i in f],m)
 def beam(self,p0,p1,w,h,m):
  d=np.array(p1)-p0;L=np.linalg.norm(d)
  if L<1e-8:return
  u=d/L;j=np.cross(u,[0,1,0]);j=np.array([1.,0,0]) if np.linalg.norm(j)<1e-8 else j/np.linalg.norm(j);k=np.cross(u,j)
  v=[p+si*j*w/2+sj*k*h/2 for p in [np.array(p0),np.array(p1)] for si,sj in [(-1,-1),(1,-1),(1,1),(-1,1)]]
  for f in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:self.face([v[i]for i in f],m)
 def cylinder(self,p0,p1,r,m,N=12):
  d=np.array(p1)-p0;u=d/np.linalg.norm(d);j=np.cross(u,[0,1,0]);j=np.array([1.,0,0])if np.linalg.norm(j)<1e-8 else j/np.linalg.norm(j);k=np.cross(u,j)
  v=[p+r*(math.cos(t)*j+math.sin(t)*k)for p in [np.array(p0),np.array(p1)]for t in np.linspace(0,2*np.pi,N,endpoint=False)]
  for i in range(N):self.face([v[i],v[(i+1)%N],v[(i+1)%N+N],v[i+N]],m)
  self.face(v[:N][::-1],m);self.face(v[N:],m)
 def rail(self,pts,base,h=.95,m=7,w=.028,light=False):
  for p,q in zip(pts,pts[1:]):
   p=np.array(p);q=np.array(q)
   for y in [.43,h]:self.cylinder(p+[0,y,0],q+[0,y,0],w,8 if light and y==h else m)
   for t in np.linspace(0,1,max(2,int(np.linalg.norm(q-p)/.85)+1)):
    x=p+(q-p)*t;self.cylinder(x,x+[0,h+.015,0],w,m)
 def ring(self,s,y,b,rad=.29,m=21):
  for j in range(20):
   t=j*2*np.pi/20;t1=(j+1)*2*np.pi/20
   self.cylinder(xyz(s+rad*np.cos(t),y+rad*np.sin(t),b),xyz(s+rad*np.cos(t1),y+rad*np.sin(t1),b),.061,0 if j//3%2 else m,N=8)
 def save(self,name):
  V=np.asarray(self.v,np.float32);F=np.asarray(self.f,np.int32);M=np.asarray(self.m,np.int16);UV=np.asarray(self.uv,np.float32)
  assert np.isfinite(V).all() and F.max()<len(V) and len(F)==len(M)==len(UV) and M.max()<len(MATS)
  np.savez_compressed(P/name,V=V,F=F,M=M,UV=UV)
  return {'vertices':len(V),'triangles':len(F),'boundsXYZ':[V.min(0).tolist(),V.max(0).tolist()]}
def hull(mesh):
 # Rounded broad stern and narrower bow; unseen exact width/keel inferred.
 # Plan length 25.0m from triangulated stern–bow anchors, beam 7.0m inferred.
 s=np.array([-13,-12.6,-11.6,-9,-6,-2,2,6,9,11,12,12.7]);w=np.array([1.90,2.85,3.30,3.50,3.50,3.50,3.48,3.40,3.15,2.55,1.65,.25])
 levels=[(WATER-.68,.70,1),(WATER+.02,.95,1),(WATER+.58,1.,1),(WATER+.76,1.,2),(-8.16,1.,0),(-7.94,.99,0)]
 for (y0,k0,m0),(y1,k1,m1) in zip(levels,levels[1:]):
  for side in [-1,1]:
   for j in range(len(s)-1):
    mesh.face([xyz(s[j],y0,side*w[j]*k0),xyz(s[j+1],y0,side*w[j+1]*k0),xyz(s[j+1],y1,side*w[j+1]*k1),xyz(s[j],y1,side*w[j]*k1)],m0)
  for j in [0,len(s)-1]:
   mesh.face([xyz(s[j],y0,-w[j]*k0),xyz(s[j],y0,w[j]*k0),xyz(s[j],y1,w[j]*k1),xyz(s[j],y1,-w[j]*k1)],m0)
 for j in range(len(s)-1):mesh.face([xyz(s[j],-7.94,-w[j]),xyz(s[j+1],-7.94,-w[j+1]),xyz(s[j+1],-7.94,w[j+1]),xyz(s[j],-7.94,w[j])],6)
 # Distinct navy upper rub rail and silver continuous stripe.
 for side in [-1,1]:
  for j in range(len(s)-1):
   mesh.beam(xyz(s[j],-8.27,side*w[j]),xyz(s[j+1],-8.27,side*w[j+1]),.13,.15,1)
   mesh.beam(xyz(s[j],-7.96,side*w[j]),xyz(s[j+1],-7.96,side*w[j+1]),.09,.08,7)
 return s,w
def cabin(m):
 # Lower cabin body with recessed windows / glazed central interior, not a navigable interior.
 m.box(-11.6,10.5,-7.94,-5.64,-3.04,3.04,0)
 for s0,s1 in [(-11.6,-8.0),(-7.7,-5.5),(8.9,10.5)]:
  for side in [-1,1]:
   b=side*3.04
   for s in np.arange(s0+.28,s1-.28,1.05):
    m.box(s,s+.52,-7.25,-6.65,b-.028,b+.028,4)
    for x in [s,s+.52]:m.box(x-.026,x+.026,-7.27,-6.62,b-.036,b+.036,5)
 # Continuous glazed mid-side; warm panels interspersed with dark windows visible at dusk.
 for side in [-1,1]:
  b=side*3.055
  for i,s in enumerate(np.arange(-5.45,8.9,1.11)):
   m.box(s+.025,s+1.05,-7.48,-5.88,b-.035,b+.035,11 if i%4 else 9)
   m.box(s-.035,s+.035,-7.52,-5.84,b-.055,b+.055,5)
   if i%4==0:m.box(s+.12,s+.92,-7.41,-7.28,b-.040,b+.04,20)
 # Lower side subtly curved independent decorative teal/navy bands; no copied source pixels.
 for side in [-1,1]:
  for ss in [(-11.6,-5.8),(7.9,10.5)]:
   samples=np.linspace(*ss,32)
   for j in range(3):
    for p,t in zip(samples,samples[1:]):
     y0=-8.02+.28*j+.52*np.sin((p-ss[0])/(ss[1]-ss[0])*2.8);y1=-8.02+.28*j+.52*np.sin((t-ss[0])/(ss[1]-ss[0])*2.8)
     m.beam(xyz(p,y0,side*3.10),xyz(t,y1,side*3.10),.055,.09,2 if j%2==0 else 3)
 # Rounded top deck rim broader than cabin walls, with near-side fascia sign panel.
 m.box(-12.35,10.9,-5.82,-5.57,-3.53,3.53,0)
 for side in [-1,1]:
  b=side*3.53
  m.beam(xyz(-12.35,-5.60,b),xyz(10.9,-5.60,b),.07,.12,1)
  m.box(-9.2,10.5,-5.48,-4.10,b-.045,b+.045,0)
  m.beam(xyz(-9.2,-4.10,b),xyz(10.5,-4.10,b),.045,.061,8)
 # Bold red fascia marker abstracted from observed photograph, not a boat identity or copied advertisement artwork.
 # Heart occurrence observed, simple independent mathematical heart outline.
 for side in [1]:
  b=side*3.584
  tt=np.linspace(0,2*np.pi,64,endpoint=False);v=[]
  for t in tt:
   x=16*np.sin(t)**3/17
   y=(13*np.cos(t)-5*np.cos(2*t)-2*np.cos(3*t)-np.cos(4*t))/17
   v.append(xyz(x*.52,-4.46+y*.52,b))
  m.face(v,12)
  # Independent simple red fascia blocks communicate distant color without inventing unreadable text.
  for lo,hi in [(-7.45,-1.25),(1.25,8.1)]:
   for s in np.arange(lo,hi-.2,.55):
    m.box(s,s+.28,-4.84,-4.24,b-.008,b+.008,12)
  # Circular red/white medallion appearance, independent rings, no logo.
  for j in range(26):
   t=2*np.pi*j/26;t1=2*np.pi*(j+1)/26
   m.cylinder(xyz(-6.43+.40*np.cos(t),-4.57+.40*np.sin(t),b),xyz(-6.43+.40*np.cos(t1),-4.57+.40*np.sin(t1),b),.052,12,N=6)
 # Open rear and forward upper deck rail, warm strip highlights.
 for side in [-1,1]:
  m.rail([xyz(-12.2,-5.55,side*3.31),xyz(-10.7,-5.55,side*3.51),xyz(-9.23,-5.55,side*3.51)],-5.55,1.08,7,.028,True)
  m.rail([xyz(10.52,-5.55,side*3.50),xyz(11.85,-5.55,side*2.02),xyz(12.55,-5.55,side*.32)],-5.55,1.08,7,.028,True)
 m.rail([xyz(-12.3,-5.55,-3.27),xyz(-12.6,-5.55,0),xyz(-12.3,-5.55,3.27)],-5.55,1.08,7,.029,True)
 # Raised white bridge cabin and central curved green glass canopy.
 m.box(-6.5,-3.5,-4.89,-2.86,-2.52,2.52,0)
 m.box(-6.5,-6.43,-3.95,-3.04,-2.32,2.32,4)
 for side in [-1,1]:
  m.box(-6.20,-3.72,-3.99,-3.07,side*2.52-.035,side*2.52+.035,4)
  for s in [-6.2,-5.45,-4.62,-3.72]:m.box(s-.038,s+.038,-4.07,-3.,side*2.57-.03,side*2.57+.03,5)
  m.beam(xyz(-6.5,-2.77,side*2.60),xyz(-3.6,-2.77,side*2.60),.10,.09,0)
 # canopy top observed as a green segmented curved glazed strip.
 for k in range(7):
  s0=-3.45+k*1.72;s1=s0+1.64
  for j in range(14):
   b0=-2.55+5.10*j/14;b1=-2.55+5.10*(j+1)/14
   y0=-3.27+.67*math.sqrt(max(0,1-(b0/2.55)**2));y1=-3.27+.67*math.sqrt(max(0,1-(b1/2.55)**2))
   m.face([xyz(s0,y0,b0),xyz(s1,y0,b0),xyz(s1,y1,b1),xyz(s0,y1,b1)],10 if j%4 else 9)
   if j%2==0:m.beam(xyz(s0,y0,b0),xyz(s0,y1,b1),.065,.055,5)
  for b in [-2.55,2.55]:
   m.cylinder(xyz(s0,-5.55,b),xyz(s0,-3.27,b),.043,7)
 # Actual mast apex anchor retained; detailed equipment inferred from source visibility.
 mast=np.array(q['mast_top']['point']);base=mast.copy();base[1]=-2.75
 m.cylinder(base,mast,.080,0,N=14)
 for i,y in enumerate([-2.08,-1.45,-.82,-.16]):
  p=mast.copy();p[1]=y;m.beam(p-.72*n,p+.72*n,.065,.06,0);m.cylinder(p,p+.24*np.array([0,1,0]),.08,7)
 # Small red stern flag seen in reference, independent plain color and no exact emblem.
 q0=xyz(-11.2,-4.58,-2.2);q1=q0+[0,1.35,0];m.cylinder(q0,q1,.032,5)
 m.face([q1,q1+1.05*a+[0,-.10,0],q1+1.05*a+[0,-.54,0],q1+[0,-.47,0]],13)
 for b in [-3.41,3.41]:
  for s in [-10.,8.7]:m.ring(s,-4.85,b,.27,21)
def dock(m):
 # Static floating platform deck based loosely on observed service box base,
 # not a navigable route or measured actual dimensions.
 deck=-8.13
 m.box(-11.8,12.7,WATER-.48,deck,4.1,8.75,15)
 m.box(-11.8,12.7,WATER-.12,WATER+.16,4.1,8.75,23)
 m.box(-11.8,12.7,deck-.13,deck,4.1,8.75,17)
 for s in np.arange(-11.8,12.7,.22):
  m.box(s,min(s+.015,12.7),deck,deck+.006,4.1,8.75,22)
 # Grey gray/red-picket edge rails observed on existing shore-side dock.
 for b in [4.15,8.68]:
  for s in np.arange(-11.6,12.6,.16):
   m.beam(xyz(s,deck+.06,b),xyz(s,deck+.96,b),.036,.036,16)
  for h in [.10,.98]:m.beam(xyz(-11.65,deck+h,b),xyz(12.6,deck+h,b),.06,.07,16)
 # A short local water-facing visual bridge stub only (no link to walk/shore).
 # Outer measured white eave [253.99,-4.52,554.13] and truss bottom
 # [252.82,-6.25,555.26]; terminate bounded rather than fabricate full route.
 s0,s1=9.8,12.9;b0,b1=8.75,16.75;bridgeY=-6.45
 m.box(s0,s1,bridgeY-.46,bridgeY,b0,b1,15)
 for b in np.arange(b0,b1,1.35):
  for s in [s0,s1]:
   m.beam(xyz(s,bridgeY,b),xyz(s,-4.52,b),.08,.08,18)
   m.beam(xyz(s,bridgeY,b),xyz(s,-4.52,min(b+1.35,b1)),.08,.08,18)
 for s in [s0,s1]:
  for y in [bridgeY,-4.52]:m.beam(xyz(s,y,b0),xyz(s,y,b1),.09,.09,18)
 for j in range(14):
  s=s0+(s1-s0)*j/14;s2=s0+(s1-s0)*(j+1)/14;mid=(s0+s1)/2
  y0=-4.52+.25*math.sqrt(max(0,1-((s-mid)/((s1-s0)/2))**2));y1=-4.52+.25*math.sqrt(max(0,1-((s2-mid)/((s1-s0)/2))**2))
  m.face([xyz(s,y0,b0),xyz(s2,y1,b0),xyz(s2,y1,b1),xyz(s,y0,b1)],18)
 # Measured upper service box and bounded adjacent platform fixtures.
 p=np.array(d['white_service_box_base']['point']);delta=p-O;ss=delta@a;bb=delta@n
 m.box(ss-.25,ss+.25,deck,deck+1.40,bb-.25,bb+.25,18)
 m.box(ss-.19,ss+.19,deck+.56,deck+1.26,bb+.251,bb+.257,5)
 # dark small shelter, red cylinders independently modeled as visual landmarks.
 m.box(1.7,4.4,deck,deck+2.0,5.6,7.5,19)
 m.box(1.4,4.7,deck+2.05,deck+2.13,5.28,7.74,18)
 for s in [5.25,7.3,-6.25]:
  m.cylinder(xyz(s,deck,6.77),xyz(s,deck+.70,6.77),.22,21)
 for s in [-10,-5,0,5,10]:m.cylinder(xyz(s,WATER-.05,4.0),xyz(s,WATER+.8,4.0),.26,14)
if __name__=='__main__':
 boat=Mesh();hull(boat);cabin(boat);bst=boat.save('signal-moored-excursion-vessel-measured-datum.npz')
 docks=Mesh();dock(docks);dst=docks.save('signal-near-floating-dock-measured-datum.npz')
 mats=[{'id':i,'name':k,'baseColor':c,'roughness':r,'metallic':m,'emissionStrength':e}for i,(k,c,r,m,e) in enumerate(MATS)]
 (P/'materials-public.json').write_text(json.dumps({'materials':mats,'limits':'Independently authored approximation of photographed colors; no raw photo pixels, logo, OCR or texture maps.'},indent=2))
 out={'status':'isolated measured-datum visual candidates; NOT selected in current scene, no global water correction or public route','referenceSourceCameraTrain':[63,65,67,69],'reserve':[62,70],'estimatedPhotoWaterY':WATER,'selectedSceneWaterY':-5.56,'longAxisXZ':a[[0,2]].tolist(),'shoreSideNormalXZ':n[[0,2]].tolist(),'centerlineReferenceXZ':O[[0,2]].tolist(),'candidateLengthM':25.7,'candidateBeamM':7.0,'candidateBeamStatus':'inferred, not independently measured','boat':bst,'dock':dst,'limits':['No exact named vessel identity. Red heart and approximate color-block fascia are independent physical marker approximations, not photographed advertisement copied.','Hull forms, unseen opposite surfaces, exact cabin/roof dimensions, deck heights and underwater shape remain authored estimates.','Dock visual strip and short canopy stub only; no walking routes, boarding, ticketing, boat ride, collision or user-transfer mechanics.','Dry dock geometry is independently below current modeled water elevation; true water tide datum not established. Keep candidate isolated until parent resolves.']}
 (P/'geometry-public.json').write_text(json.dumps(out,indent=2));print(out)
