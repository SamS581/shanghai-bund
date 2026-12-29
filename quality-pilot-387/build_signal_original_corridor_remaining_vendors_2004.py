"""Optional anonymous mobile river-edge vendor scenery. Source captures
constrain three separately triangulated umbrella apexes and apparent span; fabric construction, two lit
cart bodies, wheels, signage-free trim and exact transient placement inferred.
This is not a permanent feature or a recovered individual person."""
from pathlib import Path
import bpy,numpy as np,json,runpy,math
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
M=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_original_corridor_refined_deck_2004.py'));mesh=M['mesh'];material=M['material']
def build(illuminated=True):
 D=json.load(open(R/'original-corridor-remaining-vendor-fits-private.json'));out=[]
 for ix,d in enumerate(D):
  candidates=[]
  for reg in ('fifth','sixth'):
   V=np.asarray(json.load(open(R/f'original-corridor-{reg}-refined-deck-private.json'))['vertices']).reshape(-1,31,3);ds=np.linalg.norm(V.reshape(-1,3)[:,:2]-np.array(d['base'][:2]),axis=1);k=int(ds.argmin());off=ds[k];candidates.append((float(off),V,int(k)//31,int(k)%31,reg))
  off,V,i,j,reg=min(candidates,key=lambda q:q[0]);assert off<.8 and j<6 and 2<i<len(V)-2
  out.append(build_one(d,ix,V,i,j,reg,illuminated))
 return {'vendors':out,'limits':'Training-only measured red shade apexes, source apparent widths; modeled anonymous unbranded mobile cabinet profiles and positions, lighting inferred. Optional scenery.'}
def build_one(d,ix,V,i,j,reg,illuminated=True):
 apex=np.array(d['apex']);Z=np.array([0.,0.,1.]);T=V[i+2,15]-V[i-2,15];T[2]=0;T/=np.linalg.norm(T);W=V[i,-1]-V[i,0];W[2]=0;W-=T*(T@W);W/=np.linalg.norm(W)
 width=float(np.clip(d['apparentWidthM'],1.6,2.8));base=V[i,j].copy();base[:2]=apex[:2];floor=base[2];assert 1.8<apex[2]-floor<3.6
 red=material('2004 vendor inferred muted red cloth',(.25,.018,.028),.79);seam=material('2004 vendor seam faded vermilion',(.34,.036,.045),.73);metal=material('2004 vendor stainless trim',(.39,.40,.40),.40,.70);boxmat=material('2004 vendor lower warm brown cabinet',(.19,.102,.063),.62);white=material('2004 vendor painted light cabinet',(.65,.67,.60),.44);black=material('2004 vendor black rubber',(.012,.014,.014),.83);glass=material('2004 vendor inferred glazed display',(.37,.68,.62),.23,.02);glow=material('2004 vendor opaque lighted display diffuser',(.78,.95,.88),.30,0.,3.4 if illuminated else 0.)
 def point(x,y,z):return base+T*x+W*y+Z*z
 def box(n,x0,x1,y0,y1,z0,z1,m,bevel=.012):
  v=[point(x,y,z) for z in (z0,z1) for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))];o=mesh('2004 optional vendor '+n,v,[[3,2,1,0],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],m)
  if bevel:b=o.modifiers.new('Small rounded enclosure corners','BEVEL');b.width=bevel;b.segments=2
  return o
 def rod(n,a,b,r,m):
  # Explicit ring geometry avoids repeated operator-driven whole-scene
  # dependency graph refreshes for dozens of tiny rods and wheels.
  a=np.asarray(a,float);b=np.asarray(b,float);v=b-a;v/=np.linalg.norm(v).clip(1e-8);up=np.array([0.,0.,1.]) if abs(v[2])<.9 else np.array([1.,0.,0.]);u=np.cross(v,up);u/=np.linalg.norm(u);w=np.cross(v,u);ang=np.arange(12)*2*np.pi/12;ring=r*(np.cos(ang)[:,None]*u+np.sin(ang)[:,None]*w);verts=np.concatenate([a+ring,b+ring]);faces=[[k,(k+1)%12,(k+1)%12+12,k+12]for k in range(12)]+[list(range(11,-1,-1)),list(range(12,24))]
  o=mesh('2004 optional vendor '+n,verts,faces,m)
  for p0 in o.data.polygons:p0.use_smooth=len(p0.vertices)==4

 # Broad octagonal fabric with slight scalloped tension at each seam.
 radius=width/2;top=apex[2]-floor;segments=48;vv=[point(0,0,top)]
 for radiusFactor,h in ((.36,.12),(.74,.28),(1.,.44)):
  for k in range(segments):
   a=2*np.pi*k/segments;facet=math.cos(np.pi/8)/math.cos((a+np.pi/8)%(np.pi/4)-np.pi/8);rr=radius*radiusFactor*facet;vv.append(point(rr*math.cos(a),rr*math.sin(a),top-h-.018*math.sin(a*8)**2))
 ff=[(0,1+k,1+(k+1)%segments)for k in range(segments)]
 for layer in range(2):
  s=1+layer*segments;t=s+segments
  ff += [(s+k,t+k,t+(k+1)%segments,s+(k+1)%segments) for k in range(segments)]
 o=mesh('2004 optional vendor tensioned octagonal umbrella',vv,ff,red);mod=o.modifiers.new('Thin fabric thickness','SOLIDIFY');mod.thickness=.004
 edge=vv[-segments:];bottom=[p-Z*(.10+.018*np.sin(k*np.pi/3)**2)for k,p in enumerate(edge)];mesh('2004 optional vendor fabric valance',edge+bottom,[(k,(k+1)%segments,segments+(k+1)%segments,segments+k)for k in range(segments)],red)
 for k in range(0,segments,6):rod('umbrella stitched rib',vv[0],edge[k],.008,seam)
 rod('umbrella central pole',point(0,0,.55),vv[0],.025,metal)
 # Paired display cabinets parallel to shore, not actual commercial branding.
 for x in (-.55,.67):
  box('lower rolling cabinet',x-.48,x+.48,-.36,.32,.16,.74,boxmat,.025)
  box('pale upper counter edge',x-.52,x+.52,-.40,.36,.70,.80,white)
  box('dark inner shelf',x-.44,x+.44,-.31,.26,.81,1.58,boxmat)
  box('illuminated plain front',x-.45,x+.45,.268,.285,.85,1.63,glow)
  for xx in (x-.49,x+.49):box('slim white upright',xx-.024,xx+.024,-.36,.34,.78,1.69,white)
  box('glass front inset',x-.45,x+.45,.292,.307,.84,1.62,glass)
  box('white lid',x-.53,x+.53,-.39,.36,1.66,1.73,white)
  for z in (.90,1.15,1.41):box('display shallow shelf division',x-.41,x+.41,.311,.325,z,z+.025,metal,.004)
  for xx in (x-.34,x+.34):
   for y in (-.29,.26):rod('small cart wheel',point(xx,y-.035,.115),point(xx,y+.035,.115),.105,black)
  if illuminated:
   ld=bpy.data.lights.new('2004 vendor approximate soft display glow','AREA');ld.energy=24.;ld.color=(.76,1.,.92);ld.shape='RECTANGLE';ld.size=.80;ld.size_y=.55;ob=bpy.data.objects.new(ld.name,ld);bpy.context.collection.objects.link(ob);ob.location=point(x,.325,1.22);ob.rotation_euler=Vector(-W).to_track_quat('-Z','Y').to_euler()
 bpy.context.view_layer.update();return dict(region=reg,trainingViews=d['trainingRows'],medianTrainingPx=d['medianPx'],medianLeaveOneTrainingPx=d['leaveOneMedianPx'],approximateUmbrellaWidthM=width,modeledCabinets=2,illuminated=illuminated,limits='Optional inferred transient vendor with measured canopy apex; no branding, faces, or permanent placement claimed.')
