"""Mix a fixed, corroborated native ground atlas onto existing physical
plaza bands only. Alpha zero retains previous physical and photo materials.
No reprojected dynamic objects, no modification to the walking surface.
"""
import bpy,numpy as np,json,time
from mathutils import Vector
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-plaza-native-1685';s=bpy.context.scene;cam=s.camera
meta=json.load(open(J/'signal-plaza-paving-bands-candidate/continuous-plaza-geometry-v1-public.json'))
r=json.load(open(O/'plaza-native-public.json'))
# Only the current selected physical plaza bands; require their observed UV
# layer or exact existing 1637 mesh identifier. Never affect stairs or terrain.
obs=[o for o in s.objects if o.type=='MESH' and not o.hide_render and ('1637 continuous paving bands' in o.name or '1637 continuous paving bands' in o.data.name or ('Observed source atlas' in o.data.uv_layers and 'Physical ST repeat' in o.data.uv_layers))]
if not obs:
 print('No exact existing ground object, available plaza surfaces:')
 for o in s.objects:
  if o.type=='MESH' and any(k in o.name.lower() for k in ['plaza','paving','stone','lower ground']):print(o.name,o.data.name,len(o.data.polygons),[u.name for u in o.data.uv_layers])
 raise RuntimeError('No exact plaza band geometry found; no modification')
atlas=bpy.data.images.load(str(O/'plaza-native-rgba-private.png'));atlas.alpha_mode='STRAIGHT'
# Use actual world XZ geometric coordinates rather than mutable per-corner UV.
# The atlas holes and clipped bounds prevent bleed into any other region.
lo,hi=np.array(meta['observedAtlasBoundsST']);orig=np.array(meta['originXZ']);ss=np.array(meta['directionS_XZ']);tt=np.array(meta['directionT_XZ'])
cache={}
for ob in obs:
 for k,mat in enumerate(ob.data.materials):
  if mat is None or not mat.use_nodes:continue
  if mat.name not in cache:
   new=mat.copy();new.name='1685 corroborated ground '+mat.name;n=new.node_tree.nodes;l=new.node_tree.links;out=next((x for x in n if x.bl_idname=='ShaderNodeOutputMaterial' and x.is_active_output),None)
   if not out or not out.inputs['Surface'].is_linked:continue
   old=out.inputs['Surface'].links[0].from_socket;l.remove(out.inputs['Surface'].links[0])
   g=n.new('ShaderNodeNewGeometry');sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';sub.inputs[1].default_value=(orig[0],-orig[1],0.);l.new(g.outputs['Position'],sub.inputs[0])
   UV=n.new('ShaderNodeCombineXYZ')
   for j,t in enumerate([ss,tt]):
    v=n.new('ShaderNodeVectorMath');v.operation='DOT_PRODUCT';v.inputs[1].default_value=(t[0],-t[1],0.);l.new(sub.outputs[0],v.inputs[0]);a=n.new('ShaderNodeMath');a.operation='SUBTRACT';a.inputs[1].default_value=float(lo[j]);l.new(v.outputs['Value'],a.inputs[0]);b=n.new('ShaderNodeMath');b.operation='DIVIDE';b.inputs[1].default_value=float(hi[j]-lo[j]);l.new(a.outputs[0],b.inputs[0]);l.new(b.outputs[0],UV.inputs[j])
   tex=n.new('ShaderNodeTexImage');tex.image=atlas;tex.extension='CLIP';l.new(UV.outputs[0],tex.inputs['Vector']);em=n.new('ShaderNodeEmission');l.new(tex.outputs['Color'],em.inputs['Color']);em.inputs['Strength'].default_value=1.;mix=n.new('ShaderNodeMixShader');l.new(tex.outputs['Alpha'],mix.inputs[0]);l.new(old,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface']);new.cycles.emission_sampling='NONE';cache[mat.name]=new
  ob.data.materials[k]=cache[mat.name]
r.update({'modifiedObjects':[x.name for x in obs],'unchangedPolygons':sum(len(x.data.polygons)for x in obs),'materialCopies':len(cache),'views':[]})
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array([-25.,-2.,5.])
def w(v):return Vector((v[0],-v[2],v[1]))
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=10;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
for lab,c in [('source65-plaza',C[65]),('source62-plaza',C[62]),('source70-plaza',C[70]),('walk-plaza',c0)]:
 cam.location=w(c);cam.rotation_euler=(w(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(lab+'.png'));st=time.time();bpy.ops.render.render(write_still=True);r['views'].append({'label':lab,'seconds':time.time()-st});(O/'plaza-native-render-public.json').write_text(json.dumps(r,indent=2))
s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-native-plaza-1685.blend'))
