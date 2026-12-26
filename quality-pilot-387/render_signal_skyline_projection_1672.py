"""Project one native calibrated source photograph onto existing mapped
far-city physical 3D surfaces, with a rasterized model-depth occlusion gate.
No background billboard or screen-space photograph. Unsupported regions
retain previous physical/photographic material. Evaluate other viewpoints.
"""
import bpy,numpy as np,json,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-skyline-projection-1672';s=bpy.context.scene
D=json.load(open(O/'skyline-depth-export-public.json'));c=np.array(D['cameraWorldBlender']);basis=np.array(D['cameraBasisBlender'])
group=bpy.data.node_groups.new('1672 source65 metric depth-gated skyline projection','ShaderNodeTree')
group.interface.new_socket(name='Color',in_out='OUTPUT',socket_type='NodeSocketColor');group.interface.new_socket(name='Weight',in_out='OUTPUT',socket_type='NodeSocketFloat')
n=group.nodes;l=group.links;o=n.new('NodeGroupOutput');g=n.new('ShaderNodeNewGeometry');sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';sub.inputs[1].default_value=c;l.new(g.outputs['Position'],sub.inputs[0])
dots=[]
for k in range(3):
 q=n.new('ShaderNodeVectorMath');q.operation='DOT_PRODUCT';q.inputs[1].default_value=basis[:,k];l.new(sub.outputs['Vector'],q.inputs[0]);dots.append(q.outputs['Value'])
def math(op,a,b=None):
 q=n.new('ShaderNodeMath');q.operation=op
 if hasattr(a,'bl_idname'):l.new(a,q.inputs[0])
 else:q.inputs[0].default_value=a
 if b is not None:
    if hasattr(b,'bl_idname'):l.new(b,q.inputs[1])
    else:q.inputs[1].default_value=b
 return q.outputs[0]
def addscale(x,scale,offset):return math('ADD',math('MULTIPLY',x,scale),offset)
zu=math('DIVIDE',dots[0],dots[2]);zv=math('DIVIDE',dots[1],dots[2])
u=addscale(zu,1200/1800,.5);v=addscale(zv,1200/1200,.5);uv=n.new('ShaderNodeCombineXYZ');l.new(u,uv.inputs['X']);l.new(v,uv.inputs['Y'])
pic=n.new('ShaderNodeTexImage');pic.name='1672 actual calibrated skyline radiance source65';pic.image=bpy.data.images.load(str(O/'source65-skyline-alpha-private.png'),check_existing=True);pic.image.alpha_mode='STRAIGHT';pic.extension='CLIP';pic.interpolation='Linear';l.new(uv.outputs[0],pic.inputs['Vector'])
dep=n.new('ShaderNodeTexImage');dep.name='1672 rasterized model axial depth';dep.image=bpy.data.images.load(str(O/'source65-city-depth-private.png'),check_existing=True);dep.image.colorspace_settings.name='Non-Color';dep.interpolation='Closest';dep.extension='CLIP';l.new(uv.outputs[0],dep.inputs['Vector'])
sep=n.new('ShaderNodeSeparateColor');sep.mode='RGB';l.new(dep.outputs['Color'],sep.inputs[0]);zmap=math('MULTIPLY',sep.outputs[0],4096)
err=math('ABSOLUTE',math('SUBTRACT',zmap,dots[2]));tol=addscale(dots[2],.0028,2.4);soft=math('MAXIMUM',math('SUBTRACT',1.,math('DIVIDE',err,tol)),0.)
foreground=math('GREATER_THAN',dots[2],30.);weight=math('MULTIPLY',math('MULTIPLY',pic.outputs['Alpha'],soft),foreground)
# Depth gate fades near occlusion boundaries; no artificial sky
# or photographed water is applied to geometry. Single fixed anchor.
weight=math('MULTIPLY',weight,.96);l.new(pic.outputs['Color'],o.inputs['Color']);l.new(weight,o.inputs['Weight'])
cf=bpy.data.collections['1667 mapped far bank scenic geometry'];obs=[ob for ob in cf.objects if ob.type=='MESH' and ob.name not in ('mapped far east land actual bank','actual far east retaining shoreline','actual far east bank walk strip')]
cache={}
for ob in obs:
 for i,mat in enumerate(ob.data.materials):
    if not mat or not mat.use_nodes:continue
    if mat.name not in cache:
        new=mat.copy();new.name='1672 projected '+mat.name;nn=new.node_tree.nodes;ll=new.node_tree.links;out=next((x for x in nn if x.bl_idname=='ShaderNodeOutputMaterial' and x.is_active_output),None)
        if not out or not out.inputs['Surface'].is_linked:continue
        old=out.inputs['Surface'].links[0].from_socket;ll.remove(out.inputs['Surface'].links[0])
        q=nn.new('ShaderNodeGroup');q.node_tree=group;em=nn.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.0
        ll.new(q.outputs['Color'],em.inputs['Color']);mix=nn.new('ShaderNodeMixShader');ll.new(q.outputs['Weight'],mix.inputs[0]);ll.new(old,mix.inputs[1]);ll.new(em.outputs[0],mix.inputs[2]);ll.new(mix.outputs[0],out.inputs['Surface']);cache[mat.name]=new
    ob.data.materials[i]=cache[mat.name]
# Source-coordinate fixed tests and actual walking-eye translations.
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array(cfg['targetXYZ'])-c0
cam=s.camera
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=12;s.cycles.adaptive_threshold=.13;s.render.use_persistent_data=True
rows=[];report={'projectedMappedObjects':len(obs),'duplicatedPhysicalMaterials':len(cache),'modelDepthToleranceM':'2.4+0.0028*axialDistanceM','fitCamera':65,'sourceWeightMax':.96,'limits':'Fixed calibrated source radiance projects only onto explicitly mapped physical surfaces with model-depth gate and conservative photo alpha, not reconstructed source geometry. Occlusions and map silhouette errors remain, unsupported surfaces retain prior material. Source62/70 are candidate-reserve, not independent whole-photo prior sphere holdouts.'}
for label,cc in [('source65',C[65]),('source62',C[62]),('source70',C[70]),('walk-eye',c0),('walk-translated',c0+[-.45,0,-4.])]:
 cam.location=world(cc);cam.rotation_euler=(world(cc+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(label+'-projected-dusk.png'));st=time.time();bpy.ops.render.render(write_still=True);rows.append({'view':label,'seconds':time.time()-st})
 report['views']=rows;(O/'skyline-projected-render-public.json').write_text(json.dumps(report,indent=2))
s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-skyline-projection-1672.blend'))
