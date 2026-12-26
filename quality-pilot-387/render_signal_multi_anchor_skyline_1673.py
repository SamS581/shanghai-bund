"""Three calibrated image anchors on the same mapped physical 3D surfaces.
Every anchor has its own model-depth occlusion and source-mask gate. Smooth
camera-position weighting, nearest anchor emphasis, retained physical prior
where no view covers surface. No source-photo panorama placed in scene.
"""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-multi-anchor-skyline-1673';s=bpy.context.scene;cam=s.camera
S=J/'signal-skyline-projection-1672';old=bpy.data.node_groups['1672 source65 metric depth-gated skyline projection']
gdata={65:json.load(open(S/'skyline-depth-export-public.json'))}
groups={65:old}
for i in(60,73):
 D=json.load(open(O/f'source{i}-depth-public.json'));gdata[i]=D
 group=old.copy();group.name=f'1673 source{i} metric depth gated';n=group.nodes
 sub=next(x for x in n if x.bl_idname=='ShaderNodeVectorMath' and x.operation=='SUBTRACT');sub.inputs[1].default_value=D['cameraWorldBlender']
 src=next(x for x in n if x.bl_idname=='ShaderNodeTexImage' and 'radiance' in x.name);src.image=bpy.data.images.load(str(O/f'source{i}-skyline-alpha-private.png'),check_existing=True);src.image.alpha_mode='STRAIGHT'
 dep=next(x for x in n if x.bl_idname=='ShaderNodeTexImage' and 'depth' in x.name);dep.image=bpy.data.images.load(str(O/f'source{i}-depth-private.png'),check_existing=True);dep.image.colorspace_settings.name='Non-Color'
 groups[i]=group
G=bpy.data.node_groups.new('1673 three depth gated skyline sources','ShaderNodeTree');G.interface.new_socket(name='Color',in_out='OUTPUT',socket_type='NodeSocketColor');G.interface.new_socket(name='Weight',in_out='OUTPUT',socket_type='NodeSocketFloat')
n=G.nodes;l=G.links;out=n.new('NodeGroupOutput');cc=n.new('ShaderNodeCombineXYZ');cc.name='1673 actual viewer position'
# Runtime camera position is evaluated at each render/animation frame.
# Keep real-time successor simply updating this parameter from eye pose.
for i,key in enumerate(('LOC_X','LOC_Y','LOC_Z')):
 d=cc.inputs[i].driver_add('default_value').driver;d.type='AVERAGE';v=d.variables.new();v.type='TRANSFORMS';v.name='position';v.targets[0].id=cam;v.targets[0].transform_type=key;v.targets[0].transform_space='WORLD_SPACE'
xy=n.new('ShaderNodeVectorMath');xy.operation='MULTIPLY';xy.inputs[1].default_value=(1,1,0);l.new(cc.outputs[0],xy.inputs[0])
def mm(op,a,b=None):
 q=n.new('ShaderNodeMath');q.operation=op
 if hasattr(a,'bl_idname'):l.new(a,q.inputs[0])
 else:q.inputs[0].default_value=a
 if b is not None:
  if hasattr(b,'bl_idname'):l.new(b,q.inputs[1])
  else:q.inputs[1].default_value=b
 return q.outputs[0]
def vv(op,a,b):
 q=n.new('ShaderNodeVectorMath');q.operation=op
 l.new(a,q.inputs[0])
 if op=='SCALE':l.new(b,q.inputs['Scale'])
 else:l.new(b,q.inputs[1])
 return q.outputs[0]
ds={};children={}
for i in (60,65,73):
 q=n.new('ShaderNodeGroup');q.node_tree=groups[i];children[i]=q
 d=n.new('ShaderNodeVectorMath');d.operation='DISTANCE';l.new(xy.outputs[0],d.inputs[0]);c=np.array(gdata[i]['cameraWorldBlender']);c[2]=0;d.inputs[1].default_value=c;ds[i]=mm('MULTIPLY',d.outputs['Value'],d.outputs['Value'])
minimum=mm('MINIMUM',mm('MINIMUM',ds[60],ds[65]),ds[73])
pref=None;sumw=None;sumc=None
for i in (60,65,73):
 # Stable soft nearest preference: exponential of squared distance
 # relative to nearest anchor, sigma 6m. Smooth, no abrupt cuts.
 pl=mm('POWER',math.e,mm('MULTIPLY',mm('SUBTRACT',ds[i],minimum),-1/(2*6**2)))
 w=mm('MULTIPLY',pl,children[i].outputs['Weight']);col=vv('SCALE',children[i].outputs['Color'],w)
 pref=pl if pref is None else mm('ADD',pref,pl);sumw=w if sumw is None else mm('ADD',sumw,w);sumc=col if sumc is None else vv('ADD',sumc,col)
normal=mm('DIVIDE',1.,mm('MAXIMUM',sumw,.00001));color=vv('SCALE',sumc,normal);weight=mm('DIVIDE',sumw,mm('MAXIMUM',pref,.00001))
# Fade to old physical material if the camera leaves this anchor zone.
fade=mm('MAXIMUM',mm('SUBTRACT',1.,mm('DIVIDE',mm('MAXIMUM',mm('SUBTRACT',minimum,625.),0.),1875.)),0.)
weight=mm('MULTIPLY',weight,fade);l.new(color,out.inputs['Color']);l.new(weight,out.inputs['Weight'])
changed=0
for mat in bpy.data.materials:
 if not mat.name.startswith('1672 projected ') or not mat.use_nodes:continue
 for q in mat.node_tree.nodes:
  if q.bl_idname=='ShaderNodeGroup' and q.node_tree==old:q.node_tree=G;changed+=1
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array(cfg['targetXYZ'])-c0
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=12;s.cycles.adaptive_threshold=.13;s.render.use_persistent_data=True
rows=[];rep={'fitCameras':[60,65,73],'candidateReserveCameras':[62,70],'projectedMaterialsChanged':changed,'sigmaM':6,'farFadeM':[25,50],'limits':'Camera weighted source radiance is depth gated on same explicit mapped surfaces; irregular shape errors remain. Source62 and70 withheld only from these candidate fits, not previous pipeline. No screen-space photograph or new route.'}
for label,c in [('source62',C[62]),('source70',C[70]),('source65',C[65]),('walk-eye',c0),('walk-translated',c0+[-.45,0,-4.]),('walk-between-anchors',c0+[7.,0,12.])]:
 cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update()
 actual=[float(cc.inputs[j].default_value)for j in range(3)]
 s.render.filepath=str(O/(label+'-multi-dusk.png'));st=time.time();bpy.ops.render.render(write_still=True);rows.append({'view':label,'seconds':time.time()-st,'cameraBlender':list(cam.location),'evaluatedDriverPosition':actual,'driverErrorM':float(np.linalg.norm(np.array(actual)-np.array(cam.location)))})
 rep['views']=rows;(O/'skyline-multi-anchor-render-public.json').write_text(json.dumps(rep,indent=2))
s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-multi-anchor-skyline-1673.blend'))
