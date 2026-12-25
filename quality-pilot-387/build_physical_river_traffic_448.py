"""Physical 3D river traffic, ported from earlier project photo-informed
Shanghai passenger ferry and historical Captain 8 model. Stable vessel
models move along real mapped Huangpu bank geometry. No claim of exact live
vessel identity or current route; approximate illustrative traffic."""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';R=np.asarray(json.load(open(p/'shoreline-430/banks.json'))['rows']);s=bpy.context.scene
def mat(name,c,rough=.5,metal=0,em=None):
 m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes.get('Principled BSDF');n.inputs['Base Color'].default_value=(*c,1);n.inputs['Roughness'].default_value=rough;n.inputs['Metallic'].default_value=metal
 if em:n.inputs['Emission Color'].default_value=(*em,1);n.inputs['Emission Strength'].default_value=.35
 return m
white=mat('vessel ivory painted hull',(.71,.72,.68),.48,.1);navy=mat('vessel blue lower hull',(.035,.075,.12),.44,.15);red=mat('vessel passenger ferry red',(.42,.025,.028),.45,.12);glass=mat('vessel dark reflective glass',(.035,.077,.085),.22,.4,em=(.95,.60,.24));metal=mat('vessel stainless railing',(.52,.56,.57),.28,.65);deck=mat('vessel deck surface',(.26,.23,.17),.75);led=mat('vessel blue mast light',(.04,.15,.42),.3,.2,em=(.035,.24,.9))
foam=bpy.data.materials.new('subtle physical wake foam');foam.use_nodes=True;n=foam.node_tree.nodes;l=foam.node_tree.links;out=next(x for x in n if x.type=='OUTPUT_MATERIAL');bs=n.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.56,.65,.64,1);bs.inputs['Roughness'].default_value=.84
uv=n.new('ShaderNodeTexCoord');sep=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],sep.inputs[0]);fade=n.new('ShaderNodeMath');fade.operation='SUBTRACT';fade.inputs[0].default_value=1;l.new(sep.outputs[1],fade.inputs[1]);noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=20.;noise.inputs['Detail'].default_value=3.;l.new(uv.outputs['UV'],noise.inputs['Vector']);mix=n.new('ShaderNodeMath');mix.operation='MULTIPLY';l.new(noise.outputs['Fac'],mix.inputs[0]);l.new(fade.outputs[0],mix.inputs[1]);weight=n.new('ShaderNodeMath');weight.operation='MULTIPLY';weight.inputs[1].default_value=.65;l.new(mix.outputs[0],weight.inputs[0]);tr=n.new('ShaderNodeBsdfTransparent');mx=n.new('ShaderNodeMixShader');l.new(weight.outputs[0],mx.inputs[0]);l.new(tr.outputs[0],mx.inputs[1]);l.new(bs.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],out.inputs['Surface'])
def local(v):return (float(v[0]),-float(v[2]),float(v[1]))
def mesh(parent,name,P,F,m,uvs=None):
 me=bpy.data.meshes.new(name);me.from_pydata([local(v) for v in P],[],F);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o);o.parent=parent;me.materials.append(m)
 if uvs:
  u=me.uv_layers.new(name='UVMap')
  for k,loop in enumerate(me.loops):u.data[k].uv=uvs[loop.vertex_index]
 return o
def box(parent,name,x,y,z,w,h,d,m,bevel=.10):
 P=[(x+ax*w/2,y+ay*h/2,z+az*d/2) for ay in [-1,1] for ax,az in [(-1,-1),(1,-1),(1,1),(-1,1)]];o=mesh(parent,name,P,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],m)
 if bevel:
  mod=o.modifiers.new('manufactured rounding','BEVEL');mod.width=bevel;mod.segments=2
 return o
def rod(parent,name,a,b,r,m):
 A=Vector(a);C=Vector(b);v=(C-A).normalized();u=v.cross(Vector((0,1,0)))
 if u.length<1e-5:u=v.cross(Vector((1,0,0)))
 u.normalize();w=v.cross(u);N=8;P=[tuple(center+r*(math.cos(2*math.pi*j/N)*u+math.sin(2*math.pi*j/N)*w)) for center in (A,C) for j in range(N)];F=[tuple(reversed(range(N))),tuple(range(N,2*N))]+[(j,(j+1)%N,(j+1)%N+N,j+N) for j in range(N)];return mesh(parent,name,P,F,m)
def hull(parent,name,sec,m):
 pts=[];F=[];cross=[[-1,1],[-1,.67],[-.9,.25],[-.55,.03],[0,0],[.55,.03],[.9,.25],[1,.67],[1,1],[0,1]];N=len(cross)
 for z,w,top,bottom in sec:pts.extend([(a*w,bottom+t*(top-bottom),z) for a,t in cross])
 for j in range(len(sec)-1):
  for k in range(N):a=j*N+k;b=j*N+(k+1)%N;F.append((a,b,b+N,a+N))
 F.append(tuple(reversed(range(N))));F.append(tuple(range((len(sec)-1)*N,len(sec)*N)));o=mesh(parent,name,pts,F,m)
 for face in o.data.polygons:face.use_smooth=True
 return o
def rails(g,z0,z1,x,y):
 rod(g,'vessel deck rail',(x,y,z0),(x,y,z1),.045,metal)
 for z in np.arange(z0,z1,2.3):rod(g,'vessel deck upright',(x,y-.80,z),(x,y,z),.028,metal)
def wake(g,beam,length):
 for side in [-1,1]:
  V=[];F=[];UV=[]
  for k in range(24):
   t=k/23;z=-length/2-length*1.25*t;x=side*(beam*.43+beam*1.4*t);w=beam*(.10+.15*t)
   for q in [-1,1]:V.append((x+q*w/2,.025,z));UV.append((.5+.5*q,t))
   if k:F.append((2*k-2,2*k-1,2*k+1,2*k))
  mesh(g,'world geometry tapered wake ribbon',V,F,foam,UV)
def parent(name):
 o=bpy.data.objects.new(name,None);bpy.context.collection.objects.link(o);return o
# Passenger shuttle ~30 m (earlier source-informed geometry).
g=parent('physical Shanghai passenger ferry illustrative')
hull(g,'passenger ferry red shaped hull',[[-15,.4,1.65,-.8],[-13,3.1,1.4,-1],[-7,4.1,1.4,-1.2],[5,4.1,1.4,-1.2],[12,3.3,1.55,-1],[15,.32,1.9,-.75]],red)
hull(g,'passenger ferry curved red superstructure',[[-12,3.55,6.1,1.6],[-10,3.68,6.4,1.6],[-5,3.68,6.55,1.6],[0,3.67,6.4,1.6],[4,3.57,5.85,1.6],[7,3.45,5.,1.6],[10,3.12,3.95,1.6],[12,2.78,2.65,1.65]],red)
for side in [-1,1]:
 for z in np.arange(-10,6.5,1.65):
  box(g,'ferry window pale frame',side*3.70,3.05,z,.10,1.50,1.18,white,.04);box(g,'ferry dark glass',side*3.77,3.05,z,.09,1.34,1.03,glass,.025)
 for z in np.arange(-9.5,.5,1.6):
  box(g,'ferry upper window frame',side*3.70,5.13,z,.10,1.35,1.18,white,.04);box(g,'ferry upper dark glass',side*3.77,5.13,z,.07,1.18,1.,glass,.025)
 rails(g,-11,12,side*3.95,2.5)
box(g,'ferry rounded bridge',0,7.18,1.55,5.35,1.70,5.0,white,.4)
for k in range(-2,3):box(g,'ferry bridge windshield',k*.94,7.25,4.08,.80,1.29,.13,glass,.05)
for side in [-1,1]:box(g,'ferry side bridge window',side*2.68,7.3,1.5,.1,1.15,3.2,glass,.05)
box(g,'ferry bridge cap',0,8.12,1.55,5.8,.25,5.45,white,.09);rod(g,'ferry radio mast',(0,8,2),(0,10.7,2),.08,metal);wake(g,8.2,30)
# Earlier historical Captain 8, 66m length/12.8m beam/31.7m mast.
c=parent('physical Captain 8 historical cruise vessel illustrative')
hull(c,'cruise vessel blue hull',[[-33,.35,5.3,-1.25],[-31,3.4,5.05,-1.4],[-27,5.6,4.8,-1.65],[-19,6.35,4.5,-1.75],[-6,6.4,4.4,-1.75],[12,6.25,4.3,-1.7],[23,5.55,4.25,-1.6],[29,3.6,4.4,-1.4],[33,.25,4.9,-1.12]],navy)
box(c,'cruise lower deck',0,4.45,0,12.1,.4,55,white,.12);box(c,'cruise lower cabin',0,6.25,-2,11.35,3.55,47,white,.35);box(c,'cruise mid cabin',0,9.25,-7,9.4,2.65,33,white,.25);box(c,'cruise upper cabin',0,11.6,-17,7.15,2.25,16,white,.25);box(c,'cruise upper deck',0,13,-17,7.8,.35,18.5,deck,.10)
for side in [-1,1]:
 for z in np.arange(-23,19.1,2.75):box(c,'cruise lower illuminated window',side*5.72,6.53,z,.08,1.70,1.85,glass,.03)
 for z in np.arange(-21,7.1,2.75):box(c,'cruise middle illuminated window',side*4.77,9.4,z,.08,1.42,1.84,glass,.03)
 for z in np.arange(-24,-10.9,2.7):box(c,'cruise upper illuminated window',side*3.64,11.58,z,.08,1.35,1.7,glass,.03)
 rails(c,-26,26,side*6.05,5.44);rails(c,-25,9,side*4.95,11.4);rails(c,-25,-8,side*3.9,13.75);rod(c,'cruise blue hull trim',(side*6.35,4.3,-29),(side*6.35,4.3,29),.08,led)
for z,h in [(-19,27.8),(-4,31.7),(16,27.2)]:
 rod(c,'cruise mast',(0,10,z),(0,h,z),.22,led)
 for dy,w in [(-2.3,3.1),(-5.8,4.2),(-9.6,4.9)]:rod(c,'cruise cross mast',(-w,h+dy,z),(w,h+dy,z),.09,metal)
 for side in [-1,1]:
  for dest in [-26,25]:rod(c,'cruise rigging',(0,h-2,z),(side*5.7,5.7,dest),.035,metal)
wake(c,12.8,66)
def position(z,f):
 w=float(np.interp(z,R[:,0],R[:,1]));e=float(np.interp(z,R[:,0],R[:,2]));return w+(e-w)*f
# Same mapped navigable river cross-section; stable animation along it.
# Use actual midriver positions in a fixed illustrative snapshot, not a live vessel.
for obj,z0,frac,sgn in [(g,82.,.36,1),(c,-268.,.66,-1)]:
 for frame in range(1,3601,120):
  z=z0+sgn*(frame-1)/24*2.9;x=position(z,frac);dx=position(z+1,frac)-position(z-1,frac);yaw=math.atan2(-dx,2.)+(math.pi if sgn<0 else 0);obj.location=(x,-z,-5.55);obj.rotation_euler[2]=yaw;obj.keyframe_insert(data_path='location',frame=frame);obj.keyframe_insert(data_path='rotation_euler',frame=frame)
 if obj.animation_data and obj.animation_data.action:
  for fc in getattr(obj.animation_data.action,'fcurves',[]):
   for k in fc.keyframe_points:k.interpolation='LINEAR'
s.frame_set(1);report={'vessels':[{'type':'Shanghai passenger ferry','lengthM':30,'beamM':8.2,'source':'Earlier photo-informed approximate authored vessel model, riverVessels.js'},{'type':'historical Captain 8 cruise boat','lengthM':66,'beamM':12.8,'mastM':31.7,'source':'Earlier source-verified published dimensions, photo-informed procedural details'}],'animation':'Physical rigid vessel geometry travels mapped actual river cross section at approximate illustrative 2.9m/s; direct animated wake meshes','limits':'Representative traffic, not live vessel position or actual incident; materials and details estimated. No copied photo overlay of water or people.'};(p/'river-traffic-448-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-448-traffic-candidate.blend'))
