"""Bounded visual-only inland terrace, two independent measured guard lines.
Same-camera comparison with the prior *unselected* boat/deck/datum trial.
No route/stair accessibility or far shore extension.
"""
import bpy,numpy as np,json,time
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-east-bank-rail-extension-candidate';O=J/'signal-raised-terrace-1697';O.mkdir(exist_ok=True)
s=bpy.context.scene;cam=s.camera
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
r=json.load(open(A/'raised-terrace-rail-and-landing-public.json'))
mats=[]
for q in r['materials']:
 m=bpy.data.materials.new('1697 '+q['name']);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*q['rgb'],1);b.inputs['Roughness'].default_value=q['roughness'];b.inputs['Metallic'].default_value=q['metallic'];mats.append(m)
# Physical stone floor, metric UVs as authored. Only the top material receives the slab PBR.
D=J/'signal-plaza-paving-bands-candidate';m=mats[5];N=m.node_tree.nodes;L=m.node_tree.links;b=N.get('Principled BSDF');u=N.new('ShaderNodeUVMap');u.uv_map='Surface UV'
# Old slab atlas repeats over 1.2m tile. Authored metric UVs are in meters; scale by 1/1.2.
v=N.new('ShaderNodeVectorMath');v.operation='SCALE';v.inputs['Scale'].default_value=1/1.2;L.new(u.outputs[0],v.inputs[0])
for fn,cs,key in [('plaza-slabs-basecolor.png','sRGB','Base Color'),('plaza-slabs-roughness.png','Non-Color','Roughness'),('plaza-slabs-height.png','Non-Color','Height')]:
 e=N.new('ShaderNodeTexImage');e.image=bpy.data.images.load(str(D/fn),check_existing=True);e.image.colorspace_settings.name=cs;e.extension='REPEAT';L.new(v.outputs[0],e.inputs[0])
 if key!='Height':L.new(e.outputs['Color'],b.inputs[key])
 else:
  bump=N.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.55;bump.inputs['Distance'].default_value=.012;L.new(e.outputs['Color'],bump.inputs['Height']);L.new(bump.outputs[0],b.inputs['Normal'])
# Optional masonry fascia: actual gray stone visible, dimensions inferred.
# Horizontal shallow seams using physical position, not pasted imagery.
m=mats[2];N=m.node_tree.nodes;L=m.node_tree.links;b=N.get('Principled BSDF');g=N.new('ShaderNodeNewGeometry');sp=N.new('ShaderNodeSeparateXYZ');L.new(g.outputs['Position'],sp.inputs[0]);math=N.new('ShaderNodeMath');math.operation='MULTIPLY';math.inputs[1].default_value=4.0;L.new(sp.outputs['Z'],math.inputs[0]);fr=N.new('ShaderNodeMath');fr.operation='FRACT';L.new(math.outputs[0],fr.inputs[0]);lt=N.new('ShaderNodeMath');lt.operation='LESS_THAN';lt.inputs[1].default_value=.035;L.new(fr.outputs[0],lt.inputs[0]);mix=N.new('ShaderNodeMixRGB');mix.inputs[1].default_value=(.41,.41,.385,1);mix.inputs[2].default_value=(.23,.23,.22,1);L.new(lt.outputs[0],mix.inputs[0]);L.new(mix.outputs[0],b.inputs['Base Color'])
meshes=[('raised-far-guard-unselected.npz','raised inland far guard'),('raised-far-curb-unselected.npz','raised inland curb'),('raised-near-guard-unselected.npz','raised inland near guard'),('raised-landing-strip-unselected.npz','bounded visual terrace landing'),('optional-near-visible-stone-fascia-unselected.npz','bounded inferred near granite fascia')]
objects=[];vertices=[]
for fn,nm in meshes:
 a=np.load(A/fn);V,F=a['V'],a['F'];mesh=bpy.data.meshes.new('1697 '+nm);mesh.from_pydata([tuple(world(v))for v in V],[],F.tolist());mesh.update()
 for m in mats:mesh.materials.append(m)
 mesh.polygons.foreach_set('material_index',a['M'].astype('i4'));uv=mesh.uv_layers.new(name='Surface UV');uv.data.foreach_set('uv',a['UV'].astype('f4').ravel())
 ob=bpy.data.objects.new('1697 '+nm,mesh);s.collection.objects.link(ob);objects.append(ob);vertices.extend([world(v) for v in V])
# No provisional stair slope added: two disconnected fits, stairs unresolved.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
# Downward support audit at both edge lines and floor interior.
support=[]
p=np.array(r['landing']['floorBoundaryXYZ'])
for t in np.linspace(.05,.95,10):
 for f in (.1,.5,.9):
  a=p[0]*(1-t)+p[1]*t;b=p[3]*(1-t)+p[2]*t;v=a*(1-f)+b*f;v[1]+=.03
  hit,co,norm,i,obj,_=s.ray_cast(dg,world(v),Vector((0,0,-1)),distance=3)
  support.append({'t':float(t),'inwardFraction':f,'hit':obj.name if hit else None,'Y':float(co.z)if hit else None})
report={'base':'CP837 unselected moored vessel plus short rail and lower water trial','addedObjects':[{'name':ob.name,'triangles':len(ob.data.polygons)}for ob in objects],'supportRays':support,'limits':'Cross-fitted inland terrace and guard visual evidence. The 14.95m² bounded landing is inferred between two rails; floor height discrepancy, far-side support and exact stair transitions unresolved. Near fascia only over earlier ground; no new navigable route. CP837 datum remains unselected.'}
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-raised-terrace-1697.blend'))
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array(cfg['targetXYZ'])-c0
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
for ob in s.objects:
 if ob.type=='MESH' and not ob.hide_render and ob.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):ob.hide_render=True
s.render.resolution_x=900;s.render.resolution_y=900;s.render.resolution_percentage=56;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0.;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
report['actualViews']=[]
for label,c in [('source65',C[65]),('source68',C[68]),('source70',C[70]),('walk',c0)]:
 cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
 proj=[world_to_camera_view(s,cam,v) for v in vertices];valid=[(q.x,1-q.y)for q in proj if q.z>0]
 if valid:
  p2=np.array(valid);roi=[float(np.clip(p2[:,0].min()-.025,0,1)),float(np.clip(p2[:,1].min()-.025,0,1)),float(np.clip(p2[:,0].max()+.025,0,1)),float(np.clip(p2[:,1].max()+.025,0,1))]
 else:roi=None
 for enabled in (False,True):
  for o in objects:o.hide_render=not enabled
  name=f"{label}-{'terrace'if enabled else 'baseline'}-preview"
  s.render.filepath=str(O/(name+'.png'));st=time.time();bpy.ops.render.render(write_still=True);report['actualViews'].append({'name':name,'seconds':time.time()-st,'referenceRegionXYXY':roi,'candidate':enabled})
  (O/'raised-terrace-render-public.json').write_text(json.dumps(report,indent=2))
