"""Recover a fixed source-supported small blue waterfront service cart.
No brand reproduction or vehicle mechanics, inferred hidden details; ray-check the
whole footprint and route camera clearance. Actual held-out photo plus walking views."""
import bpy,json,numpy as np,time,math,hashlib
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-vendor-fixtures-1954';A=J/'signal-reintegrated-context-1941';B=J/'signal-north-tower-shared-1954';G=json.load(open(O/'blue-cart-rear-plane-public.json'));T=json.load(open(O/'blue-cart-rear-bake-public.json'));D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');Q=json.load(open(A/'north-context-reserve57-public.json'))
s=bpy.context.scene;c=s.camera;ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];iv=ob.matrix_world.inverted();bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
C=np.array(G['rearAnchorXZ']);N=np.array(G['acrossLeftXZ']);S=np.array(G['southAlongXZ']);width=G['visibleRearWidthM'];length=G['inferredLengthM'];height=G['heightM']
def xz(q,d):return C+q*S+d*N
def world(q,d,y):
 x,z=xz(q,d);return Vector((x,-z,y))
def support(q,d):
 p=world(q,d,12);ok,k,no,ix=ob.ray_cast(iv@p,iv.to_3x3()@Vector((0,0,-1)),distance=30)
 if not ok:return None
 gy=float((ob.matrix_world@k).z);hit,loc,normal,idx,top,_=s.ray_cast(deps,p,Vector((0,0,-1)),distance=30)
 if not hit or not top or (top.original!=ob.original and abs(loc.z-gy)>.04):return None
 return gy
tests=[]
for q in np.linspace(-length,0,5):
 for d in np.linspace(-width/2,width/2,5):
  gy=support(q,d)
  if gy is not None:tests.append({'q':float(q),'d':float(d),'Y':gy})
assert len(tests)==25,('blocked footprint',len(tests))
ground=float(np.median([a['Y'] for a in tests]));rel=D['C'][:,[0,2]]-C;q=rel@S;d=rel@N;gap=np.hypot(np.maximum(np.maximum(q,-length-q),0),np.maximum(abs(d)-width/2,0));assert gap.min()>2.5,gap.min()
# Existing visitor centers and optional fixture overlap checked at actual position.
actor=[]
for o in s.objects:
 if o.hide_render or any(col.hide_render for col in o.users_collection):continue
 if any(x in o.name.lower() for x in ['visitor','pedestrian','person']) and o.type in ('EMPTY','MESH'):
  a=np.array([o.matrix_world.translation.x,-o.matrix_world.translation.y])-C;u=a@S;v=a@N
  dst=float(np.hypot(max(u,-length-u,0),max(abs(v)-width/2,0)))
  actor.append(dst)
assert not actor or min(actor)>.55,min(actor) if actor else None
coll=bpy.data.collections.new('1955 source-bounded blue service cart');s.collection.children.link(coll)
def mat(name,color,rough=.5,metal=0,emission=0):
 m=bpy.data.materials.new('1955 '+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if emission:b.inputs['Emission Color'].default_value=(*color,1);b.inputs['Emission Strength'].default_value=emission
 return m
def srgb(v):return np.where(v<.04045,v/12.92,((v+.055)/1.055)**2.4)
base=tuple(srgb(np.array(T['medianBlueEncodedRGB'])))
blue=mat('deep blue painted panel',base,.48,.08)
rubber=mat('tire rubber',(.016,.019,.024),.82)
steel=mat('satin aluminum strips',(.34,.38,.42),.32,.68)
roofmat=mat('pale metal roof',(.46,.50,.53),.48,.22)
dark=mat('dark chassis and seals',(.034,.043,.051),.69)
glass=mat('display glass dark',(.070,.104,.13),.24,.14)
warm=mat('interior warm display',(.84,.68,.32),.58,0,.08)
pale=mat('neutral interior package trim',(.58,.58,.52),.70)
red=mat('rear small red reflectors',(.35,.018,.015),.44)
# Baked rear is blended with base color to avoid emphasizing moving-source contamination.
rear=blue.copy();rear.name='1955 observed rear panel surface';nn=rear.node_tree.nodes;ll=rear.node_tree.links;b=nn.get('Principled BSDF');tex=nn.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(O/'blue-cart-rear-atlas-private.png'),check_existing=True);tex.image.pack();tex.extension='EXTEND'
mx=nn.new('ShaderNodeMixRGB');mx.inputs[0].default_value=.64;mx.inputs[1].default_value=(*base,1);ll.new(tex.outputs[0],mx.inputs[2]);ll.new(mx.outputs[0],b.inputs['Base Color'])
b.inputs['Emission Color'].default_value=(*base,1);b.inputs['Emission Strength'].default_value=.07
objects=[]
def mesh(name,verts,faces,material,bevel=0):
 m=bpy.data.meshes.new('1955 '+name);m.from_pydata([world(*v) for v in verts],[],faces);m.update();o=bpy.data.objects.new('1955 service cart '+name,m);coll.objects.link(o);m.materials.append(material)
 if bevel:
  mod=o.modifiers.new('rounded visible edge','BEVEL');mod.width=bevel;mod.segments=2
 objects.append(o);return o
def box(name,q,d,y,sq,sd,sy,material,bevel=.012):
 v=[(q+a*sq/2,d+b*sd/2,y+c*sy/2) for c in [-1,1] for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]]
 # local q, across to Blender transformation may invert winding; recalc via mesh faces explicit below.
 f=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)];return mesh(name,v,f,material,bevel)
def cyl(name,q,d,y,rad,l,material):
 verts=[(q+rad*math.cos(k*2*math.pi/20),d+z*l/2,y+rad*math.sin(k*2*math.pi/20))for z in [-1,1] for k in range(20)];faces=[tuple(range(19,-1,-1)),tuple(range(20,40))]+[(k,(k+1)%20,(k+1)%20+20,k+20)for k in range(20)]
 return mesh(name,verts,faces,material,.007)
H=ground+height
# Actual visible cart footprint, low chassis, four simple wheels as visual representation.
box('chassis',-length/2,0,ground+.30,length-.18,width-.11,.23,dark,.035)
for i,q0 in enumerate([-.40,-length+.40]):
 for j,d0 in enumerate([-width/2+.08,width/2-.08]):
  cyl(f'wheel {i}-{j}',q0,d0,ground+.22,.22,.16,rubber);cyl(f'hub {i}-{j}',q0,d0+(.09 if d0>0 else -.09),ground+.22,.094,.014,steel)
box('body',-length/2,0,(ground+.43+H-.075)/2,length,width-.08,H-.075-ground-.43,blue,.043)
box('roof',-length/2,0,H-.018,length+.10,width+.04,.08,roofmat,.035)
# Rear observed panel, flush physical face with fixed UV texture; body sides were not captured completely.
p0=ground+.27;p1=H-.085
P=[(.006,width/2-.065,p0),(.006,-width/2+.065,p0),(.006,-width/2+.065,p1),(.006,width/2-.065,p1)]
back=mesh('fixed observed rear panel',P,[(0,1,2,3)],rear,0);uv=back.data.uv_layers.new(name='rear UV')
for j,xy in enumerate([(0,0),(1,0),(1,1),(0,1)]):uv.data[j].uv=xy
# Narrow silver trim and handles. No invented legible lettering.
for d0 in [-width/2+.065,width/2-.065]:box('rear aluminum edge',.018,d0,(p0+p1)/2,.028,.035,p1-p0,steel,.008)
for y0 in [p0+.025,p1-.02]:box('rear horizontal edge',.018,0,y0,.03,width-.095,.032,steel,.006)
box('rear seam',.023,0,p0+.53,.019,width-.18,.009,dark,.002)
for d0 in [-width*.36,width*.36]:
 box('rear reflector',.023,d0,ground+.42,.047,.11,.048,red,.007)
 box('rear recessed handle',.026,d0,p0+.84,.05,.075,.025,steel,.006)
# River-side counter and glazed display. Hidden side appearance is inferred generic.
side=-width/2-.008;box('river side window frame',-length*.51,side,ground+1.24,length*.72,.045,.64,steel,.012)
box('river side glazed display',-length*.51,side-.028,ground+1.24,length*.67,.020,.57,glass,.008)
for k in range(3):box('indistinct warm display pane',-length*.77+k*length*.20,side-.040,ground+1.22,length*.15,.012,.42,warm,.007)
box('side counter surface',-length*.51,side-.05,ground+.88,length*.73,.16,.043,roofmat,.012)
for q0 in [-length*.84,-length*.18]:box('thin vertical corner trim',q0,side-.04,ground+1.06,.045,.02,1.25,steel,.005)
box('front opaque window',-length-.014,0,ground+1.24,.025,width*.70,.48,glass,.02)
box('front step',-length-.07,0,ground+.27,.14,width*.66,.075,dark,.014)
# Check no underlying path edits and ensure floor support was from exact deck.
rep={'limits':'Training-only fixed rear plane and ground-supported small static service cart, visual generic vehicle details. Source rear texture uses corroborated samples and inferred blue fill; other faces, wheels and visible counter inferred. No branding/identity or real mechanics. Central camera-capture spine kept clear.','groundY':ground,'fitGroundY':G['groundYApprox'],'supportSamples':tests,'minimumCameraCenterClearanceM':float(gap.min()),'minimumExistingActorClearanceM':float(min(actor))if actor else None,'objects':[o.name for o in objects],'views':[]}
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
def w(p):return Vector((p[0],-p[2],p[1]))
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'seconds':time.time()-t});(O/'blue-cart-render-public.json').write_text(json.dumps(rep,indent=2))
# Source57 is exact same mode baseline CP941, no fitting from it.
c.location=w(Q['C']);c.rotation_euler=(w(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=Q['W'];s.render.resolution_y=Q['H'];c.data.lens=36*Q['F']/Q['W'];render('source57-blue-cart')
# New actual walking position 6m south, 4m riverward of fixture, confirmed deck.
p=xz(6,-4.2);g=support(6,-4.2);assert g is not None
eye=np.array([p[0],g+1.65,p[1]]);aim=np.array([C[0],ground+1.1,C[1]]);c.location=w(eye);c.rotation_euler=(w(aim)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=900;s.render.resolution_y=562;c.data.lens=36*620/1050;render('eye-cart')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-north-blue-cart-1955.blend'))
