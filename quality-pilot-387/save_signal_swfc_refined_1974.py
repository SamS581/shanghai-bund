"""Actual CP957 offline prior/candidate comparison. Six-sided real world
upper shell and a physically open aperture, native fixed actual dusk atlas.
Only the spatially compatible old SWFC fragments are hidden."""
import bpy,numpy as np,json,time,sys
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];A=np.load(O/'east-training-triangulation-private.npz')['A'];s=bpy.context.scene;cam=s.camera
D=np.load(O/'east-swfc-refined-geometry-private.npz');P=D['points'];U=D['uv'];F=D['faces'];materialIds=D['materials'];join=float(D['joinHeight']);fit=np.load(O/'east-swfc-aperture-area-fit-private.npz');p=fit['outer'];hole=fit['portal'];X0,Z0,phi=p[:3];anchors=np.load(O/'east-swfc-refined-angular-private.npz')['anchors']
def w(p):return Vector((p[0],-p[2],p[1]))
verts=[w(q)for q in P];faces=[tuple(dict.fromkeys(map(int,f)))for f in F];mesh=bpy.data.meshes.new('1972 architect informed SWFC with true portal');mesh.from_pydata(verts,[],faces);mesh.update()
uv=mesh.uv_layers.new(name='Six physical facade UV strips');vi=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',vi);uv.data.foreach_set('uv',np.float32(U[vi]).ravel())
ob=bpy.data.objects.new('1972 refined physical World Financial Center true aperture',mesh);s.collection.objects.link(ob)
m=bpy.data.materials.new('1972 SWFC fixed native dusk facade radiance');m.use_nodes=True;n=m.node_tree.nodes;n.clear();L=m.node_tree.links
a=n.new('ShaderNodeTexImage');b=n.new('ShaderNodeTexImage');mix=n.new('ShaderNodeMixRGB');L.new(a.outputs['Color'],mix.inputs[1]);L.new(b.outputs['Color'],mix.inputs[2]);em=n.new('ShaderNodeEmission');L.new(mix.outputs['Color'],em.inputs['Color']);out=n.new('ShaderNodeOutputMaterial');L.new(em.outputs[0],out.inputs['Surface']);mesh.materials.append(m)
images=[bpy.data.images.load(str(O/f'east-swfc-refined-radiance{i}-private.png'))for i in range(4)];a.image=b.image=images[0]
inner=bpy.data.materials.new('1973 dusk inferred portal reveal captured edge colour');inner.use_nodes=True;nodes=inner.node_tree.nodes;nodes.clear();links=inner.node_tree.links;em=nodes.new('ShaderNodeEmission')
rgb=np.array([127.,136.,152.])/255;linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
em.inputs['Color'].default_value=(*linear,1.);out=nodes.new('ShaderNodeOutputMaterial');links.new(em.outputs[0],out.inputs['Surface']);mesh.materials.append(inner)
assert len(mesh.polygons)==len(materialIds)
for poly,idx in zip(mesh.polygons,materialIds):poly.material_index=int(idx)
# Verify the designed portal is a genuine unobstructed through-hole.
axis=np.array([np.cos(phi),0,np.sin(phi)]);normal=np.array([-np.sin(phi),0,np.cos(phi)])
mid=np.array([X0,(hole[0]+hole[1])/2,Z0])+hole[4]*axis
tree=BVHTree.FromPolygons(verts,faces,all_triangles=False);hit=tree.ray_cast(w(mid+normal*100),w(-normal),200)[0];assert hit is None,'Portal center is not physically open'
# Verify solid material at the upper bridge in the same direction.
solid=mid.copy();solid[1]=min(488,hole[1]+6);solidHit=tree.ray_cast(w(solid+normal*100),w(-normal),200)[0];assert solidHit is not None,'Expected solid bridge missing'
frag=bpy.data.objects['measured upperLandmarks'];records=[]
for i,slot in enumerate(frag.material_slots):
 orig=slot.material;mm=orig.copy();mm.name='1972 local SWFC duplicate upper fragment gate';n=mm.node_tree.nodes;L=mm.node_tree.links;out=n.get('Material Output');old=out.inputs['Surface'].links[0].from_socket;pos=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');L.new(pos.outputs['Position'],sep.inputs[0]);comb=n.new('ShaderNodeCombineXYZ');L.new(sep.outputs[0],comb.inputs[0]);L.new(sep.outputs[1],comb.inputs[1]);dist=n.new('ShaderNodeVectorMath');dist.operation='DISTANCE';L.new(comb.outputs[0],dist.inputs[0]);dist.inputs[1].default_value=(float(X0),-float(Z0),0.)
 def mathnode(op,x,y):
  t=n.new('ShaderNodeMath');t.operation=op
  for j,v in enumerate([x,y]):
   if hasattr(v,'node'):L.new(v,t.inputs[j])
   else:t.inputs[j].default_value=float(v)
  return t.outputs[0]
 mask=mathnode('MULTIPLY',mathnode('LESS_THAN',dist.outputs['Value'],95),mathnode('GREATER_THAN',sep.outputs['Z'],join-.15))
 tr=n.new('ShaderNodeBsdfTransparent');mi=n.new('ShaderNodeMixShader');L.new(mask,mi.inputs[0]);L.new(old,mi.inputs[1]);L.new(tr.outputs[0],mi.inputs[2]);L.new(mi.outputs[0],out.inputs['Surface']);records.append((i,orig,mm))

# Set the structurally qualified physical portal with inferred mode-specific
# reveal radiance. Add genuine camera station-driven four-atlas material.
for i,orig,mm in records:frag.material_slots[i].material=mm
ob.hide_render=False
n=m.node_tree.nodes;L=m.node_tree.links
for node in list(n):
 if node.type in ['TEX_IMAGE','MIX_RGB']:n.remove(node)
em=next(x for x in n if x.type=='EMISSION');v=n.new('ShaderNodeValue');v.name='1974 world station relative to reference';dr=v.outputs[0].driver_add('default_value').driver;dr.type='SCRIPTED'
av=w(A[0]);offset=float(C[64]@A[0])
for label,t in zip(['cx','cy','cz'],['LOC_X','LOC_Y','LOC_Z']):
 var=dr.variables.new();var.name=label;var.type='TRANSFORMS';var.targets[0].id=cam;var.targets[0].transform_type=t;var.targets[0].transform_space='WORLD_SPACE'
dr.expression=' + '.join(f'({float(k):.12g})*{label}'for k,label in zip(av,['cx','cy','cz']))+f'-({offset:.12g})'
tex=[]
for i,im in enumerate(images):
 node=n.new('ShaderNodeTexImage');node.name=f'1974 fixed native SWFC atlas {i}';node.image=im;tex.append(node)
out=tex[0].outputs['Color']
for k in range(3):
 ramp=n.new('ShaderNodeMapRange');ramp.clamp=True;ramp.interpolation_type='SMOOTHSTEP';L.new(v.outputs[0],ramp.inputs['Value']);ramp.inputs['From Min'].default_value=float(anchors[k]);ramp.inputs['From Max'].default_value=float(anchors[k+1]);ramp.inputs['To Min'].default_value=0;ramp.inputs['To Max'].default_value=1
 blend=n.new('ShaderNodeMixRGB');L.new(ramp.outputs['Result'],blend.inputs[0]);L.new(out,blend.inputs[1]);L.new(tex[k+1].outputs['Color'],blend.inputs[2]);out=blend.outputs['Color']
L.new(out,em.inputs['Color'])
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y)
settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']}
cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.render.resolution_x=2400;s.render.resolution_y=1400;s.render.resolution_percentage=100;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=0;cam.data.shift_y=(1400*.78-700)/2400;cam.data.lens=36*1350/2400;s.render.use_border=s.render.use_crop_to_border=True
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
plan=json.load(open(O/'east-swfc-refined-render-public.json'));rep={'limits':'Geometry candidate with real through-portal, observed native actual color and inferred reveal edge radiance, continuous camera station blending. Selected only after separate actual walking test.','portalCenterRayClear':True,'bridgeRayBlocked':True,'driverTests':[]}
for row in [64,82]:
 q=next(q for q in plan['views']if q['row']==row and q['variant']=='designed');x,y,X,Y=q['crop'];cam.location=w(C[row]);cam.rotation_euler=w(A[2]).to_track_quat('-Z','Y').to_euler();s.render.border_min_x=x/2400;s.render.border_max_x=X/2400;s.render.border_min_y=1-Y/1400;s.render.border_max_y=1-y/1400
 bpy.context.view_layer.update();s.render.filepath=str(O/f'east-swfc{row}-selected-driver-private.png');t=time.time();bpy.ops.render.render(write_still=True);rep['driverTests'].append({'row':row,'seconds':time.time()-t,'stationM':float((C[row]-C[64])@A[0])})
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,val in settings.items():setattr(s.render,k,val)
for k,val in cycles.items():setattr(s.cycles,k,val)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
s['1974 SWFC physical candidate']='Architect-informed fitted physical upper form, genuine trapezoid aperture, native dusk material and source-edge inferred reveal. Prior lower ring matched. Portal image alignment still imperfect.'
bpy.ops.file.pack_all();target=O/'signal-dusk-stairwell-two-towers-candidate-1974.blend';bpy.ops.wm.save_as_mainfile(filepath=str(target));rep['saved']=target.name;(O/'east-swfc-selection-driver-public.json').write_text(json.dumps(rep,indent=2))
