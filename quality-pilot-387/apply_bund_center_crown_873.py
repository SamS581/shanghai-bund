"""Physical Bund Center landmark replace generic extruded mapped box.
Actual calibrated crown envelope, official building dimensions, source
silhouette-informed tier proportions. Architectural form is authored;
exact petals, hidden elevations, materials and lighting are estimates.
No photographs pasted into sky, no source heldout colors."""
import bpy,math,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387');d=p/'bund-center-871';R=json.load(open(d/'fit-872-public.json'))
cx,cz=R['centerXZ'];rad=R['outerRadiusM'];top=R['highestPetalHeightM'];edge=R['outerTipHeightM'];base=top-R['publishedCrownHeightM']
old=bpy.data.objects.get('solid building ovt-84cb5149-611f-4985-b284-d4579d593c69');assert old
old.hide_render=True
objects=[];mats=[]
def mat(name,col,rough=.55,metal=0.,emit=None):
 m=bpy.data.materials.new('873 '+name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;bs.inputs['Metallic'].default_value=metal
 if emit is not None:bs.inputs['Emission Color'].default_value=(*emit,1);bs.inputs['Emission Strength'].default_value=0.
 mats.append(m);return m
stone=mat('silver limestone vertical piers',(.37,.39,.38),.72)
stone2=mat('dark concrete spandrels',(.22,.25,.25),.76)
glass=mat('blue grey glazed offices',(.09,.15,.19),.27,.30)
glasslit=mat('occupied window subtle warm light',(.19,.22,.19),.33,.18,(1.,.67,.32))
metal=mat('crown stainless ribs',(.53,.57,.58),.24,.73,(1.,.64,.15))
ringmat=mat('crown pale metallic bands',(.45,.49,.49),.36,.52,(1.,.66,.18))
dark=mat('dark upper roof',(.12,.15,.16),.67)
# Local structure orientation approximately toward east-north water approach.
theta=math.radians(-32);u=np.array([math.cos(theta),math.sin(theta)]);v=np.array([-u[1],u[0]])
def pos(x,z,h):
 q=np.array([cx,cz])+u*x+v*z;return (float(q[0]),float(-q[1]),float(h))
def mesh(name,vs,faces,ma,indices=None,smooth=False):
 me=bpy.data.meshes.new('873 '+name);me.from_pydata([pos(*q) for q in vs],[],faces);me.update()
 o=bpy.data.objects.new('873 '+name,me);bpy.context.collection.objects.link(o)
 for m in ma:me.materials.append(m)
 for i,f in enumerate(me.polygons):f.material_index=indices[i] if indices else 0;f.use_smooth=smooth
 objects.append(o.name);return o
def box(name,x0,x1,z0,z1,y0,y1,ma):
 V=[(x,z,y) for y in (y0,y1) for x,z in ((x0,z0),(x1,z0),(x1,z1),(x0,z1))]
 return mesh(name,V,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],[ma])
def cyl(name,r0,r1,y0,y1,ma,n=64):
 V=[(r*math.cos(t),r*math.sin(t),y) for r,y in [(r0,y0),(r1,y1)] for t in np.linspace(0,2*np.pi,n,endpoint=False)]
 return mesh(name,V,[tuple(range(n-1,-1,-1)),tuple(range(n,2*n))]+[(j,(j+1)%n,(j+1)%n+n,j+n) for j in range(n)],[ma],smooth=True)
# Main vertically articulated stepped tower. Detailed individual glazing
# inserts and masonry bands, no flat grid image remap.
rng=np.random.default_rng(873)
def block_with_windows(name,x0,x1,z0,z1,y0,y1,nx,nz):
 box(name+' solid core',x0,x1,z0,z1,y0,y1,stone2)
 rows=max(1,round((y1-y0)/3.6));dy=(y1-y0)/rows;V=[];F=[];mi=[]
 def quad(a,b,c,d,k):
  idx=len(V);V.extend([a,b,c,d]);F.append((idx,idx+1,idx+2,idx+3));mi.append(k)
 for side in range(4):
  alongX=side in (0,2);nn=nx if alongX else nz;lo,hi=(x0,x1) if alongX else (z0,z1);dx=(hi-lo)/nn;fixed=(z0-.025 if side==0 else z1+.025) if alongX else (x1+.025 if side==1 else x0-.025)
  def Q(t,h,off=0):return (t,fixed+off,h) if alongX else (fixed+off,t,h)
  for i in range(nn):
   a=lo+i*dx;b=a+dx; l=a+.17*dx; r=b-.17*dx
   # vertical raised structural piers
   for j in range(rows):
    yy=y0+j*dy;yh=yy+dy;quad(Q(l,yy+.35),Q(r,yy+.35),Q(r,yh-.32),Q(l,yh-.32),1 if rng.random()<.12 else 0)
   shift=-.07 if side in (0,3) else .07
   quad(Q(a-.02,y0,shift),Q(a+.15*dx,y0,shift),Q(a+.15*dx,y1,shift),Q(a-.02,y1,shift),2)
  for j in range(rows+1):
   y=y0+j*dy;shift=-.07 if side in (0,3) else .07
   quad(Q(lo,y-.12,shift),Q(hi,y-.12,shift),Q(hi,y+.12,shift),Q(lo,y+.12,shift),2)
 mesh(name+' pane and masonry relief',V,F,[glass,glasslit,stone],mi)
# Main body visible below crown, actual silhouette narrows by two setbacks.
block_with_windows('main tower',-24,24,-24,24,-3.4,153.,10,10)
block_with_windows('central upper shaft',-18.6,18.6,-18.1,18.1,153.,base-17.2,8,8)
for i,(x,z) in enumerate([(-24,-24),(24,-24),(-24,24),(24,24)]):
 # Four vertical narrow projecting corner wings, staggered at top.
 block_with_windows('corner wing '+str(i),x-5.2,x+5.2,z-5.2,z+5.2,22.,151.5,3,3)
for i,(x,z) in enumerate([(-18.4,-18.4),(18.4,-18.4),(-18.4,18.4),(18.4,18.4)]):
 box('terminal stone pier '+str(i),x-1.30,x+1.30,z-1.30,z+1.30,151.,base-16,stone)
# Tall round top drum: glazed panels and concrete pilasters separated
# from the crown, with source-proportioned lower/upper encircling rings.
dr=rad*.63;dr0=base-17.2;cyl('circular drum',dr,dr,dr0,base,glass)
for j,(y,h) in enumerate([(dr0,.85),(dr0+7.4,.85),(base-1.4,1.32)]):cyl('encircling drum cornice '+str(j),dr+1.1,dr+1.1,y,y+h,stone)
def prism_path(name,pts,r,ma,n=8):
 vs=[];faces=[]
 for i,P in enumerate(pts):
  P=np.asarray(P);tg=np.asarray(pts[min(i+1,len(pts)-1)])-np.asarray(pts[max(0,i-1)]);tg/=np.linalg.norm(tg);q=np.cross(tg,[0,0,1] if abs(tg[2])<.95 else [1,0,0]);q/=np.linalg.norm(q);w=np.cross(tg,q)
  for a in np.linspace(0,2*np.pi,n,endpoint=False):vs.append(tuple(P+r*(q*np.cos(a)+w*np.sin(a))))
 for i in range(len(pts)-1):
  for j in range(n):faces.append((i*n+j,i*n+(j+1)%n,(i+1)*n+(j+1)%n,(i+1)*n+j))
 return mesh(name,vs,faces,[ma],smooth=True)
for j,a in enumerate(np.linspace(0,2*np.pi,24,endpoint=False)):
 r0=dr+.15;prism_path('drum stone pilaster '+str(j),[(r0*math.cos(a),r0*math.sin(a),dr0+.2),(r0*math.cos(a),r0*math.sin(a),base-.2)],.56,stone,8)
cyl('crown solid mounting rim',dr+.8,dr+2.2,base-.45,base+2.2,ringmat)
cyl('crown dark interior roof',dr*.94,dr*.94,base+1.2,base+1.5,dark)
# Two tiers of real open lotus-like curved rib contours. Tip geometry
# derived from fitted envelope, exact petal count/section is approximate.
for tier,N in [(0,16),(1,16)]:
 for j,a in enumerate(np.linspace(0,2*np.pi,N,endpoint=False)+(tier*.5)*2*np.pi/N):
  rr=(rad if tier==0 else rad*.84);yt=(edge if tier==0 else top);b=dr+1.8;half=(.19 if tier==0 else .16)
  # Center ridge and two sides converge toward pointed arch tip.
  def P(r,da,h):return (r*math.cos(a+da),r*math.sin(a+da),h)
  left=[];right=[]
  for t in np.linspace(0,1,12):
   r=b+(rr-b)*(t**.85);y=base+1.05+(yt-base-1.05)*(1-(1-t)**1.7);w=half*(1-t)**.65
   left.append(P(r,-w,y));right.append(P(r,w,y))
  prism_path(f'petal {tier}-{j} left curved rib',left,.38 if tier==0 else .30,metal)
  prism_path(f'petal {tier}-{j} right curved rib',right,.38 if tier==0 else .30,metal)
  mid=[P(b,0,base+.5),P(b+(rr-b)*.47,0,base+(yt-base)*.43),P(rr,0,yt)]
  prism_path(f'petal {tier}-{j} central rib',mid,.24,ringmat)
# Thin outer mounting ring and upper light band are actual physical solids.
cyl('gold illumination rim',dr+2.22,dr+2.22,base+.9,base+1.25,ringmat)
rep={'mappedCandidate':old.name,'centerXZ':R['centerXZ'],'crownRadiusM':rad,'highestPetalHeightM':top,'crownLowerHeightM':base,'outerTierPetalLoops':16,'innerTierPetalLoops':16,'modeledObjects':len(objects),'limits':'Crown envelope fitted from native photographs, published 190ft diameter/37ft high. Actual point structure authored from silhouettes, inferred side and hidden facade topology. Exact night light states require independent checks.'}
(d/'scene-873-public.json').write_text(json.dumps(rep,indent=2));print('873',rep,flush=True)
