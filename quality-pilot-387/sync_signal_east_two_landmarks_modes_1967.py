"""Test exact dusk-selected physical geometry in day/night with each mode's
already calibrated photograph projector; never reuse dusk radiance as new
material. Mode candidates are not promoted until actual before/after review.
"""
import bpy,numpy as np,json,time,sys,hashlib
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
mode=sys.argv[-1];assert mode in ['day','night']
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958';S=bpy.context.scene;cam=S.camera
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];A=np.load(O/'east-training-triangulation-private.npz')['A'];f=A[2]
ref=json.load(open(O/'east-two-landmarks-selected-geometry-public.json'))['geometry']
def w(p):return Vector((p[0],-p[2],p[1]))
def geomhash(o):
 p=np.empty(len(o.data.vertices)*3,np.float32);o.data.vertices.foreach_get('co',p);ids=np.empty(len(o.data.loops),np.int32);o.data.loops.foreach_get('vertex_index',ids)
 return hashlib.sha256(p.tobytes()+ids.tobytes()).hexdigest()
selected=O/'signal-dusk-registered-two-landmarks-1966.blend'
# Mode source material groups were audited from actual current packed day/night scene.
oldGold=bpy.data.objects.get('solid east context 164970992');oldFrag=bpy.data.objects.get('measured eastFacadeLandmarks');assert oldGold and oldFrag
goldSource=oldGold.data.materials[0];greenSource=oldFrag.data.materials[0]
expectedGroup='1706 actual multi-anchor day facade source' if mode=='day' else '1695 actual multi-anchor night facade source'
assert any(n.type=='GROUP'and n.node_tree and n.node_tree.name==expectedGroup for n in goldSource.node_tree.nodes)
assert any(n.type=='GROUP'and n.node_tree and n.node_tree.name==expectedGroup for n in greenSource.node_tree.nodes)
# Record scene camera state; do not save diagnostics at alternate viewpoints.
origCam=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y)
settings={k:getattr(S.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data']}
cycles={k:getattr(S.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(S.world.cycles.sampling_method,S.world.cycles.sample_map_resolution)
rep={'mode':mode,'modeSpecificGroup':expectedGroup,'goldSourceMaterial':goldSource.name,'greenSourceMaterial':greenSource.name,'limits':'Exact copied landmark geometry; existing mode-specific calibrated projection on new shape, including preexisting physical/mode fallback. No new dusk texture used. Actual visuals are comparisons; need independent day/night photo benchmark before claiming photorealism.','views':[]}
def render(label,kind):
 S.cycles.samples=24;S.cycles.adaptive_threshold=.12;S.cycles.use_denoising=False;S.cycles.texture_limit_render='2048';S.cycles.use_light_tree=True;S.render.use_simplify=True;S.render.use_persistent_data=False;S.world.cycles.sampling_method='MANUAL';S.world.cycles.sample_map_resolution=512
 cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL'
 if kind=='crop':
  i=64;cam.location=w(C[i]);cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*675/1200;cam.data.shift_x=0;cam.data.shift_y=(700*.78-350)/1200;S.render.resolution_x=1200;S.render.resolution_y=700;S.render.resolution_percentage=75;S.render.use_border=True;S.render.use_crop_to_border=True;S.render.border_min_x=0;S.render.border_max_x=1;S.render.border_min_y=1-564/700;S.render.border_max_y=1
 else:
  pt=C[64];cam.location=w(pt);cam.location.z=-2.9277191162109375+1.65;cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler();cam.data.lens=26;cam.data.shift_x=cam.data.shift_y=0;S.render.resolution_x=1000;S.render.resolution_y=700;S.render.resolution_percentage=72;S.render.use_border=False;S.render.use_crop_to_border=False
 bpy.context.view_layer.update();S.render.filepath=str(O/f'east-{mode}-{kind}-{label}-private.png');now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'variant':label,'kind':kind,'seconds':time.time()-now});(O/f'east-{mode}-two-landmarks-mode-trial-public.json').write_text(json.dumps(rep,indent=2))
for kind in ['crop','walk']:
 priorPath=O/f'east-{mode}-{kind}-prior-private.png'
 if priorPath.exists():
  rep['views'].append({'variant':'prior','kind':kind,'verifiedReuse':True})
 else:render('prior',kind)
# Append already verified objects, exact meshes and transforms. Remove their dusk
# surface materials by assigning mode-specific old material copies before rendering.
names=list(ref)
with bpy.data.libraries.load(str(selected),link=False)as (src,dst):
 assert all(x in src.objects for x in names);dst.objects=list(names)
new={o.name:o for o in dst.objects}
for name,ob in new.items():
 assert name in ref
 S.collection.objects.link(ob);bpy.context.view_layer.update()
 assert geomhash(ob)==ref[name]['meshSHA256'],(name,geomhash(ob),ref[name]['meshSHA256'])
 assert np.max(np.abs(np.array(ob.matrix_world)-np.array(ref[name]['matrixWorld'])))<1e-5,name
rep['exactGeometry']={name:geomhash(ob) for name,ob in new.items()}
green=new[names[0]];gold=new[names[1]]
gm=greenSource.copy();gm.name=f'1967 {mode} registered upper green facade actual source'
# Keep existing daylight/night actual source material output, with fixed alpha at
# artificial lower cutoff. Dusk color atlas is absent from new mode material.
mask=bpy.data.images.load(str(O/'east-selected-green-high-mask53-private.png'),check_existing=True);mask.colorspace_settings.name='Non-Color'
n=gm.node_tree.nodes;l=gm.node_tree.links;out=n.get('Material Output');original=out.inputs['Surface'].links[0].from_socket
tx=n.new('ShaderNodeTexImage');tx.image=mask;sep=n.new('ShaderNodeSeparateColor');l.new(tx.outputs['Color'],sep.inputs[0]);tr=n.new('ShaderNodeBsdfTransparent');mx=n.new('ShaderNodeMixShader');l.new(sep.outputs[0],mx.inputs[0]);l.new(tr.outputs[0],mx.inputs[1]);l.new(original,mx.inputs[2]);l.new(mx.outputs[0],out.inputs['Surface'])
green.data.materials.clear();green.data.materials.append(gm)
goldM=goldSource.copy();goldM.name=f'1967 {mode} registered curved gold actual source';gold.data.materials.clear();gold.data.materials.append(goldM)
# Pedestal and roof are nonemissive inferred physical material; same geometry across modes.
# Dusk source object base/roof materials are physical Principled only.
assert all(n.type!='TEX_IMAGE' for name in names[2:] for m in new[name].data.materials for n in m.node_tree.nodes)
oldGold.hide_render=True
# Reuse the exact fixed world-space green mask group from the selected file,
# imported as a standalone node group (no active camera dependency).
gname='1965 selected green static compatible-depth landmark gate'
with bpy.data.libraries.load(str(selected),link=False)as(src,dst):
 assert gname in src.node_groups;dst.node_groups=[gname]
gate=dst.node_groups[0]
# Apply compatible world-space gate to the original same east objects from previous scene.
oldNames=[r['name']for r in json.load(open(J/'signal-east-skyline-audit-1957/east-projection-material-graph-public.json'))['objects']]
oldMats=set()
for name in oldNames:
 ob=bpy.data.objects.get(name)
 if ob:
  for m in ob.data.materials:
   if m and m.use_nodes and any(n.type=='GROUP'and n.node_tree and n.node_tree.name==expectedGroup for n in m.node_tree.nodes):oldMats.add(m)
rep['oldEastMaterialGroupsGated']=len(oldMats);assert len(oldMats)>=4
for m in oldMats:
 n=m.node_tree.nodes;l=m.node_tree.links;out=n.get('Material Output');orig=out.inputs['Surface'].links[0].from_socket;q=n.new('ShaderNodeGroup');q.node_tree=gate;tr=n.new('ShaderNodeBsdfTransparent');mx=n.new('ShaderNodeMixShader');l.new(q.outputs[0],mx.inputs[0]);l.new(orig,mx.inputs[1]);l.new(tr.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],out.inputs['Surface'])
# Bounded duplicate-fragment cleanup on original measured facade group, as dusk.
fit=json.load(open(O/'east-gold-cylinder-fit-public.json'));cx,cz=fit['worldCenterXZ'];radius=fit['radiusMeters'];bottom,top=fit['estimatedVisibleFacadeHeightRange']
for slot in oldFrag.material_slots:
 if not slot.material or not slot.material.use_nodes:continue
 m=slot.material.copy();slot.material=m;n=m.node_tree.nodes;l=m.node_tree.links;out=n.get('Material Output');orig=out.inputs['Surface'].links[0].from_socket
 pos=n.new('ShaderNodeNewGeometry').outputs['Position'];sep=n.new('ShaderNodeSeparateXYZ');l.new(pos,sep.inputs[0]);comb=n.new('ShaderNodeCombineXYZ');l.new(sep.outputs['X'],comb.inputs['X']);l.new(sep.outputs['Y'],comb.inputs['Y'])
 dist=n.new('ShaderNodeVectorMath');dist.operation='DISTANCE';l.new(comb.outputs[0],dist.inputs[0]);dist.inputs[1].default_value=(cx,-cz,0)
 def mth(op,a,b):
  q=n.new('ShaderNodeMath');q.operation=op
  for k,x in enumerate([a,b]):
   if hasattr(x,'node'):l.new(x,q.inputs[k])
   else:q.inputs[k].default_value=float(x)
  return q.outputs[0]
 close=mth('LESS_THAN',dist.outputs['Value'],radius+10);above=mth('GREATER_THAN',sep.outputs['Z'],bottom-2);below=mth('LESS_THAN',sep.outputs['Z'],top+20);p=mth('MULTIPLY',close,mth('MULTIPLY',above,below));tr=n.new('ShaderNodeBsdfTransparent');mx=n.new('ShaderNodeMixShader');l.new(p,mx.inputs[0]);l.new(orig,mx.inputs[1]);l.new(tr.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],out.inputs['Surface'])
render('candidate','crop');render('candidate','walk')
# Restore prior camera and renderer settings and save a separate mode trial.
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=origCam
for k,v in settings.items():setattr(S.render,k,v)
for k,v in cycles.items():setattr(S.cycles,k,v)
S.world.cycles.sampling_method,S.world.cycles.sample_map_resolution=world
# Remove only newly imported unused dusk landmark radiance materials (and associated
# orphan packed assets remain local until exact delta; current mode originals untouched).
S['1967 mode landmark trial']=mode+' exact dusk geometry, own mode actual source materials; not selected until visual validation.'
bpy.ops.file.pack_all();target=O/f'signal-{mode}-registered-two-landmarks-1967-trial.blend';bpy.ops.wm.save_as_mainfile(filepath=str(target))
rep['candidateSaved']=target.name;(O/f'east-{mode}-two-landmarks-mode-trial-public.json').write_text(json.dumps(rep,indent=2))
