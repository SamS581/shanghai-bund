"""Physically reconstruct two columns and the recessed window opening in the
mapped HSBC lower dome pedestal from previously verified CC0 local daylight
face proportions. Night experiment replaces only the old flat front quad.
Exact depth and small molding/relief geometry are inferred, source facade
outer masonry remains fixed UV. Preserve older geometry in day and dusk."""
import bpy,json,os,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-pedestal-1283';r=json.load(open(p/'hsbc-front-646/portico-fit-647-private.json'));C=np.array(r['centerXZ']);ang=np.deg2rad(r['eastNormalAngleDeg']);E=Vector((np.cos(ang),-np.sin(ang),0));N=Vector((np.sin(ang),np.cos(ang),0));O=Vector((C[0],-C[1],0));old=bpy.data.objects.get('landmark 178407325 part 5');assert old and old.type=='MESH';a=[old.matrix_world@q.co for q in old.data.vertices];ns=np.array([(q-O).dot(N) for q in a]);es=np.array([(q-O).dot(E) for q in a]);ys=np.array([q.z for q in a]);lo,hi=float(ns.min()),float(ns.max());y0,y1=float(ys.min()),float(ys.max());ed=float(np.median(es));W=hi-lo;H=y1-y0
# Correct small difference between old facade normal and portico reference by
# fitting the actual front surface in east/north coordinates. Preserve its
# sloped depth and only bound the residual of that planar fit.
slope,ed0=np.linalg.lstsq(np.column_stack([ns,np.ones_like(ns)]),es,rcond=None)[0]
eResidual=es-(slope*ns+ed0)
assert W>5 and 20<y0<40 and 2<H<12 and np.ptp(eResidual)<.08,(W,H,float(np.ptp(eResidual)),y0,y1)
objects=[]
def world(u,v,depth=0.):return O+E*(ed0+slope*(hi-u*W)+depth)+N*(hi-u*W)+Vector((0,0,y0+v*H))
def material(name,col,rough=.75,em=.0):
 ma=bpy.data.materials.new('1285 '+name);ma.use_nodes=True;b=ma.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;b.inputs['Emission Color'].default_value=(col[0],col[1]*.76,col[2]*.50,1);b.inputs['Emission Strength'].default_value=em;return ma
stone=material('modeled warm limestone',(.47,.43,.36),.78,.14);glass=material('modeled recessed iron lattice glass',(.045,.038,.025),.30,.08);iron=material('modeled warm black iron',(.055,.046,.034),.5,.003)
photo=stone.copy();photo.name='1285 fixed outer masonry actual diffuse';n=photo.node_tree.nodes;l=photo.node_tree.links;b=n.get('Principled BSDF');tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(d/'pedestal-estimated-diffuse.png'),check_existing=True);tex.extension='CLIP';uv=n.new('ShaderNodeTexCoord');l.new(uv.outputs['UV'],tex.inputs[0]);l.new(tex.outputs['Color'],b.inputs['Base Color']);warm=n.new('ShaderNodeMixRGB');warm.blend_type='MULTIPLY';warm.inputs[0].default_value=.75;warm.inputs[2].default_value=(1.,.73,.49,1);l.new(tex.outputs['Color'],warm.inputs[1]);l.new(warm.outputs[0],b.inputs['Emission Color'])
def mk(name,V,F,ma,uvs=None):
 me=bpy.data.meshes.new('1285 '+name);me.from_pydata(V,[],F);me.update();obj=bpy.data.objects.new('1285 HSBC pedestal '+name,me);bpy.context.collection.objects.link(obj);me.materials.append(ma);objects.append(obj)
 if uvs:
  uv=me.uv_layers.new(name='1285 actual fixed pedestal UV')
  for f,coords in zip(me.polygons,uvs):
   for li,q in zip(f.loop_indices,coords):uv.data[li].uv=q
 return obj
def quad(name,u0,u1,v0,v1,depth,ma):
 coords=[(u0,v0),(u1,v0),(u1,v1),(u0,v1)];return mk(name,[world(*q,depth) for q in coords],[[0,1,2,3]],ma,[coords])
# Source photo window region rectangular local proportions; external masonry
# remains exact UV and never duplicates the projected columns.
u0,u1=.225,.788;v0,v1=.095,.898
for k,box in enumerate([(0,u0,0,1),(u1,1,0,1),(u0,u1,0,v0),(u0,u1,v1,1)]):quad('outer masonry '+str(k),*box,0.,photo)
quad('recessed dark window',u0,u1,v0,v1,-.55,glass)
def box(name,u0,u1,v0,v1,z0,z1,ma):
 V=[world(u,v,z) for z in [z0,z1] for u,v in [(u0,v0),(u1,v0),(u1,v1),(u0,v1)]]
 return mk(name,V,[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)],ma)
# Reveal depth, stone surrounds and physical dark mullions.
box('left jamb',u0,u0+.022,v0,v1,-.55,.03,stone)
box('right jamb',u1-.022,u1,v0,v1,-.55,.03,stone)
box('top lintel',u0,u1,v1-.033,v1,-.55,.08,stone)
box('sill',u0,u1,v0,v0+.035,-.55,.10,stone)
for u in [.366,.505,.646]:
 box('vertical glazing mullion',u-.006,u+.006,v0+.025,v1-.025,-.52,-.44,iron)
for v in [.27,.47,.67,.81]:
 box('horizontal glazing mullion',u0+.02,u1-.02,v-.009,v+.009,-.52,-.44,iron)
# Two source-visible columns, cap/foot and taper. Shape and depth inferred.
for j,u in enumerate([.349,.642]):
 profile=[(.12,.54),(.17,.48),(.21,.42),(.74,.36),(.79,.43),(.84,.50),(.87,.58)]
 V=[];F=[];K=20
 for y,rad in profile:
  for k in range(K):
   th=2*math.pi*k/K;V.append(world(u,y,-.02)+N*(rad*math.cos(th))+E*(rad*math.sin(th)))
 for m in range(len(profile)-1):
  for k in range(K):
   n=(k+1)%K;F.append([m*K+k,m*K+n,(m+1)*K+n,(m+1)*K+k])
 ob=mk('modeled cylindrical column '+str(j),V,F,stone)
 for f in ob.data.polygons:f.use_smooth=True
 box('column plinth '+str(j),u-.055,u+.055,.085,.17,-.13,.48,stone)
 box('column capital '+str(j),u-.055,u+.055,.83,.90,-.13,.48,stone)
prev=bpy.app.driver_namespace['apply_selected_923']
original=old.hide_render
def mode(m):
 old.hide_render=original;prev(m);on=m=='night' and os.getenv('BUND_HSBC_RECESS','1')=='1'
 if on:old.hide_render=True
 for o in objects:o.hide_render=not on
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1285-public.json').write_text(json.dumps({'oldObject':old.name,'mappedWidthHeightM':[W,H],'planeResidualM':float(np.ptp(eResidual)),'frontPolygonWorldM':[[float(w.x),float(w.z),float(-w.y)] for w in [world(u,v,0) for u,v in [(0,0),(1,0),(1,1),(0,1)]]],'sourceProportionWindow':[u0,u1,v0,v1],'recessDepthM':.55,'modeledColumns':2,'objects':len(objects),'limits':'True 3D opening and source-observed two-column proportions. Recess depth/radii and smaller details inferred. Exact texture on masonry only; night experimental, no source photo warped onto columns.'},indent=2));print('1285 physical recess',len(objects),flush=True)
