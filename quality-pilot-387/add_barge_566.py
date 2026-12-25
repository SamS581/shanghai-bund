"""Reference-informed moving river barge from five independently measured
waterline views. Generic cargo texture/physical geometry, no vessel identity,
actual path or exact width claim. Uses current physical water height."""
import bpy,json,math,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';r=json.load(open(p/'barge-566-measurement-public.json'));rows=json.load(open(p/'barge-566-measurement-private.json'));L=float(r['medianLengthM']);H=float(r['medianAboveWaterHeightM']);W=9.1
water=[]
for o in bpy.data.objects:
 if o.type=='MESH' and any(ma and ma.name=='rough Huangpu water' for ma in o.data.materials):
  water.extend([float((o.matrix_world@v.co).z) for v in o.data.vertices])
wy=float(np.median(water)) if water else -5.55
# Fixed representative snapshot, not nearest-camera-dependent placement.
x=float(np.median([q['center'][0] for q in rows]));z=-71.
origin=bpy.data.objects.new('566 reference-informed cargo barge root',None);bpy.context.collection.objects.link(origin);origin.location=(x,-z,wy)
def mat(name,c,rough=.5,metal=0,emit=0):
 m=bpy.data.materials.new('566 barge '+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if emit:b.inputs['Emission Color'].default_value=(*c,1);b.inputs['Emission Strength'].default_value=emit
 return m
black=mat('dark painted steel hull',(.027,.031,.034),.37,.25);rust=mat('waterline weathering',(.062,.032,.022),.60,.15);deckmat=mat('gray work deck',(.19,.19,.18),.64,.05);red=mat('red container paint',(.39,.035,.035),.52,.1);blue=mat('blue container paint',(.085,.23,.32),.53,.1);cream=mat('light cargo paint',(.58,.55,.49),.57,.1);dark=mat('dark corrugated cargo edge',(.13,.13,.12),.53,.1);white=mat('wheelhouse ivory paint',(.62,.61,.55),.41,.05);glass=mat('bridge glazing',(.025,.045,.052),.20,.12);rail=mat('steel railings',(.075,.08,.08),.38,.55);light=mat('navigation lamp',(.82,.64,.32),.3,.1,.8)
parts=[]
def mesh(name,V,F,mats,ids=None):
 me=bpy.data.meshes.new(name);me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('566 barge '+name,me);bpy.context.collection.objects.link(o);o.parent=origin;o.location=(0,0,0)
 for m in mats:me.materials.append(m)
 if ids:
  for f,i in zip(me.polygons,ids):f.material_index=i
 parts.append(o);return o
# Longitudinal axis is Blender y. Negative world z is direction of travel (+Y).
sections=[(-L*.5,0.8),(-L*.46,W*.64),(-L*.40,W*.97),(-L*.28,W),(.25*L,W),(.40*L,W*.95),(.47*L,W*.66),(.50*L,0.85)]
V=[]
for y,w in sections:
 V.extend([(-w*.38,y,-.68),(w*.38,y,-.68),(-w*.48,y,.18),(w*.48,y,.18),(-w*.5,y,1.75),(w*.5,y,1.75)])
F=[];ids=[]
for i in range(len(sections)-1):
 a=i*6;b=(i+1)*6
 F.extend([(a,a+1,b+1,b),(a,a+2,b+2,b),(a+1,b+1,b+3,a+3),(a+2,a+4,b+4,b+2),(a+3,b+3,b+5,a+5),(a+4,a+5,b+5,b+4)])
 ids.extend([0,1,1,0,0,2])
F.extend([(0,2,4,5,3,1),(len(V)-6,len(V)-4,len(V)-2,len(V)-1,len(V)-3,len(V)-5)]);ids.extend([0,0]);mesh('curved tapered hull',V,F,[black,rust,deckmat],ids)
# Batch small parts into one direct mesh per material. The previous operator
# loop forced thousands of dependency-graph updates in the full scene.
batches={}
def batch(ma,V,F):
 q=batches.setdefault(ma.name,[ma,[],[]]);j=len(q[1]);q[1].extend(V);q[2].extend([tuple(j+i for i in f) for f in F])
def cube(name,loc,dim,ma):
 x,y,z=loc;a,b,c=(d/2 for d in dim)
 V=[(x+i*a,y+j*b,z+k*c) for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
 batch(ma,V,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)])
def cyl(name,a,b,radius,ma):
 a,b=Vector(a),Vector(b);d=b-a;rot=d.to_track_quat('Z','Y');mid=(a+b)/2;V=[]
 for z in [-d.length/2,d.length/2]:
  for j in range(8):
   theta=2*math.pi*j/8;V.append(tuple(mid+rot@Vector((radius*math.cos(theta),radius*math.sin(theta),z))))
 F=[tuple(reversed(range(8))),tuple(range(8,16))]+[(j,(j+1)%8,(j+1)%8+8,j+8) for j in range(8)]
 batch(ma,V,F)
# Modular deck volumes in colors actually observed from the promenade.
cargo=[(-14.0,12.0,cream),(-1.6,12.0,red),(10.8,12.0,blue)]
for j,(yy,ll,ma) in enumerate(cargo):
 for x0 in [-1.98,1.98]:
  cube('cargo container body',(x0,yy,1.75+1.32),(3.85,ll,2.64),ma)
  for t in np.arange(yy-ll/2+.2,yy+ll/2,.48):
   # Corrugation ribs, only side faces.
   for side in [-1,1]:
    cube('container vertical rib',(x0+side*1.94,t,3.07),(.065,.10,2.48),ma)
  for side in [-1,1]:
   cube('container frame rail',(x0+side*1.95,yy,4.37),(.085,ll,.11),dark)
cube('stern bridge lower',(0,-L*.365,2.71),(6.8,6.0,1.90),white)
cube('stern bridge upper',(0,-L*.365,4.12),(5.6,3.9,1.48),white)
for side in [-1,1]:
 for t in np.linspace(-L*.365-1.48,-L*.365+1.48,4):cube('bridge side glazed window',(side*2.81,t,4.24),(.08,.67,.68),glass)
for xx in np.linspace(-2.0,2.0,5):cube('bridge front glazed window',(xx,-L*.365+1.97,4.24),(.65,.06,.7),glass)
cube('bridge roof',(0,-L*.365,4.92),(5.95,4.2,.15),white)
# Thin handrails around fore and aft working areas; no invented logos.
for side in [-1,1]:
 for lo,hi in [(-L*.44,-L*.27),(L*.31,L*.45)]:
  for y in np.linspace(lo,hi,6):cyl('deck rail post',(side*W*.43,y,1.75),(side*W*.43,y,2.55),.045,rail)
  for zz in [2.15,2.55]:cyl('deck rail horizontal',(side*W*.43,lo,zz),(side*W*.43,hi,zz),.035,rail)
for side in [-1,1]:
 cube('navigation beacon',(side*2.72,-L*.365,4.84),(.20,.22,.25),light)
for name,(ma,V,F) in batches.items():mesh(name.replace('566 barge ',''),V,F,[ma])
# Animated generic transit, no claim about real travel speed/time. Frame 1 is
# the fixed representative snapshot; user walk rendering remains one scene.
# A faint trailing V wake, attached to the generic moving boat. Its
# irregular opacity is approximate rather than a second photographed boat.
foam=bpy.data.materials.new('566 barge subtle physical wake');foam.use_nodes=True;n=foam.node_tree.nodes;l=foam.node_tree.links;out=n.get('Material Output');bs=n.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.55,.58,.57,1);bs.inputs['Roughness'].default_value=.54
tr=n.new('ShaderNodeBsdfTransparent');mix=n.new('ShaderNodeMixShader');tex=n.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=20;tex.inputs['Detail'].default_value=4;mult=n.new('ShaderNodeMath');mult.operation='MULTIPLY';mult.inputs[1].default_value=.22;l.new(tex.outputs['Fac'],mult.inputs[0]);l.new(mult.outputs[0],mix.inputs[0]);l.new(tr.outputs[0],mix.inputs[1]);l.new(bs.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface'])
for side in [-1,1]:
 V=[(side*2.1,-L*.48,.015),(side*2.5,-L*.48,.015),(side*10.5,-L*.48-32,.015),(side*10.2,-L*.48-32,.015)]
 mesh('subtle trailing wake',V,[(0,1,2,3)],[foam])
origin.keyframe_insert(data_path='location',frame=1);origin.location.y+=120.;origin.keyframe_insert(data_path='location',frame=1441);origin.location.y-=120.
try:
 for fc in origin.animation_data.action.fcurves:
  for k in fc.keyframe_points:k.interpolation='LINEAR'
except AttributeError:pass
bpy.context.scene.frame_set(1)
rep={'lengthM':L,'widthMEstimated':W,'observedMedianHeightM':H,'actualSceneWaterYM':wy,'meshParts':len(parts),'limits':'Generic physically modeled photographed-style cargo vessel; width, cabin and animation inferred, no real vessel identity or route. Actual visual and day/night mode validation required.'};(p/'barge-566-scene-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-566-barge-candidate.blend'))
