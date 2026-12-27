"""Select the qualified refined crown +
continuous lower connection. Verify runtime angular material and walking
crops. No test image appearance consulted in the new fit/atlas."""
import bpy,numpy as np,json,time,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];A=np.load(O/'east-training-triangulation-private.npz')['A'];f=A[2];s=bpy.context.scene;cam=s.camera
p=np.load(O/'east-shanghai-tower-crown-fit-private.npz')['p'];center=p[:2]
def w(p):return Vector((p[0],-p[2],p[1]))
def shell(kind):
 D=np.load(O/f'east-shanghai-tower-{kind}-geometry-private.npz');P=D['points'];U=D['uv'];anchors=D['anchors'];h,w0=P.shape[:2]
 verts=[w(q)for q in P.reshape(-1,3)];uvs=U.reshape(-1,2);faces=[]
 for j in range(h-1):
  for i in range(w0-1):
   b=j*w0+i;faces.append((b,b+w0,b+w0+1,b+1))
 mesh=bpy.data.meshes.new(f'1971 {kind} physical tower');mesh.from_pydata(verts,[],faces);mesh.update()
 uv=mesh.uv_layers.new(name='Fixed physical twisting shell UV');vi=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',vi);uv.data.foreach_set('uv',np.float32(uvs[vi]).ravel())
 ob=bpy.data.objects.new(f'1971 {kind} Shanghai Tower physical shell',mesh);s.collection.objects.link(ob)
 for q in mesh.polygons:q.use_smooth=True
 mat=bpy.data.materials.new(f'1971 {kind} actual native dusk radiance');mat.use_nodes=True;n=mat.node_tree.nodes;n.clear();L=mat.node_tree.links
 a=n.new('ShaderNodeTexImage');b=n.new('ShaderNodeTexImage');mix=n.new('ShaderNodeMixRGB');L.new(a.outputs['Color'],mix.inputs[1]);L.new(b.outputs['Color'],mix.inputs[2]);em=n.new('ShaderNodeEmission');L.new(mix.outputs['Color'],em.inputs['Color']);out=n.new('ShaderNodeOutputMaterial');L.new(em.outputs[0],out.inputs['Surface']);mesh.materials.append(mat)
 images=[bpy.data.images.load(str(O/f'east-shanghai-tower-{kind}-radiance{i}-private.png'))for i in range(4)];a.image=b.image=images[0]
 roofP=P[-1,:-1];roofCenter=roofP.mean(0);roofCenter[1]-=5
 cap=bpy.data.meshes.new(f'1971 {kind} inferred crown closure');cap.from_pydata([w(q)for q in roofP]+[w(roofCenter)],[],[(i,(i+1)%len(roofP),len(roofP))for i in range(len(roofP))]);cap.update();roof=bpy.data.objects.new(f'1971 {kind} inferred crown inward closure',cap);s.collection.objects.link(roof)
 rm=bpy.data.materials.new(f'1971 {kind} inferred dark crown enclosure');rm.use_nodes=True;bs=rm.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.08,.105,.13,1);bs.inputs['Roughness'].default_value=.38;bs.inputs['Metallic'].default_value=.5;cap.materials.append(rm)
 return {'P':P,'join':float(D['joinHeight'])if 'joinHeight'in D else 310.,'anchors':anchors,'ob':ob,'roof':roof,'a':a,'b':b,'mix':mix,'images':images}
def make_gate(ob,threshold,use_radius):
 rec=[]
 for i,slot in enumerate(ob.material_slots):
  orig=slot.material;mm=orig.copy();mm.name=f'1971 selected tower old fragment gate {ob.name}';n=mm.node_tree.nodes;L=mm.node_tree.links;out=n.get('Material Output');old=out.inputs['Surface'].links[0].from_socket;pos=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');L.new(pos.outputs['Position'],sep.inputs[0])
  def math(op,x,y):
   t=n.new('ShaderNodeMath');t.operation=op
   for j,v in enumerate([x,y]):
    if hasattr(v,'node'):L.new(v,t.inputs[j])
    else:t.inputs[j].default_value=float(v)
   return t.outputs[0]
  mask=math('GREATER_THAN',sep.outputs['Z'],threshold)
  if use_radius:
   comb=n.new('ShaderNodeCombineXYZ');L.new(sep.outputs[0],comb.inputs[0]);L.new(sep.outputs[1],comb.inputs[1]);dist=n.new('ShaderNodeVectorMath');dist.operation='DISTANCE';L.new(comb.outputs[0],dist.inputs[0]);dist.inputs[1].default_value=(float(center[0]),-float(center[1]),0.)
   mask=math('MULTIPLY',math('LESS_THAN',dist.outputs['Value'],95.),mask)
  tr=n.new('ShaderNodeBsdfTransparent');mi=n.new('ShaderNodeMixShader');L.new(mask,mi.inputs[0]);L.new(old,mi.inputs[1]);L.new(tr.outputs[0],mi.inputs[2]);L.new(mi.outputs[0],out.inputs['Surface']);rec.append((i,orig,mm))
 return rec

new=shell('refined');frag=bpy.data.objects['measured upperLandmarks'];lower=bpy.data.objects['Shanghai Tower physical lower shell'];gate2=make_gate(frag,new['join']-.05,True);gateLower=make_gate(lower,new['join']-.05,False)
for i,orig,mm in gate2:frag.material_slots[i].material=mm
for i,orig,mm in gateLower:lower.material_slots[i].material=mm
# Continuous fixed-UV radiance via actual camera position, not manual frame swap.
m=new['ob'].data.materials[0];n=m.node_tree.nodes;L=m.node_tree.links
for node in list(n):
 if node.type in ['TEX_IMAGE','MIX_RGB']:n.remove(node)
em=next(q for q in n if q.type=='EMISSION')
v=n.new('ShaderNodeValue');v.name='1971 world station relative to CP955 center';dr=v.outputs[0].driver_add('default_value').driver;dr.type='SCRIPTED'
av=w(A[0])
for label,t in zip(['cx','cy','cz'],['LOC_X','LOC_Y','LOC_Z']):
 var=dr.variables.new();var.name=label;var.type='TRANSFORMS';var.targets[0].id=cam;var.targets[0].transform_type=t;var.targets[0].transform_space='WORLD_SPACE'
offset=float(C[64]@A[0]);dr.expression=' + '.join(f'({float(k):.12g})*{label}'for k,label in zip(av,['cx','cy','cz']))+f'-({offset:.12g})'
imgs=[]
for i,im in enumerate(new['images']):
 tex=n.new('ShaderNodeTexImage');tex.image=im;tex.name=f'1971 fixed native tower atlas {i}';imgs.append(tex)
out=imgs[0].outputs['Color']
for k in range(3):
 ramp=n.new('ShaderNodeMapRange');ramp.clamp=True;ramp.interpolation_type='SMOOTHSTEP';L.new(v.outputs[0],ramp.inputs['Value']);ramp.inputs['From Min'].default_value=float(new['anchors'][k]);ramp.inputs['From Max'].default_value=float(new['anchors'][k+1]);ramp.inputs['To Min'].default_value=0;ramp.inputs['To Max'].default_value=1
 blend=n.new('ShaderNodeMixRGB');L.new(ramp.outputs['Result'],blend.inputs[0]);L.new(out,blend.inputs[1]);L.new(imgs[k+1].outputs['Color'],blend.inputs[2]);out=blend.outputs['Color']
L.new(out,em.inputs['Color'])
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y)
settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','border_min_x','border_max_x','border_min_y','border_max_y','use_simplify','use_persistent_data','filepath']}
cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']};world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
s.render.resolution_x=2400;s.render.resolution_y=1400;s.render.resolution_percentage=100;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=0;cam.data.shift_y=(1400*.78-700)/2400;cam.data.lens=36*1350/2400;s.render.use_border=True;s.render.use_crop_to_border=True
plan=json.load(open(O/'east-shanghai-tower-refined-render-public.json'))
rep={'limits':'Qualified refined physical tower, continuous runtime camera station native dusk radiance blending. Actual same-crop driver verification and two walking ground-relative views. Other selected CP955 geometry unchanged.','joinM':new['join'],'driverTests':[],'walks':[]}
for row in [64,82]:
 if (O/f'east-tower{row}-selected-driver-private.png').exists() and '--resume' in sys.argv:
  rep['driverTests'].append({'row':row,'station':float((C[row]-C[64])@A[0]),'verifiedPriorRun':True});continue
 q=next(q for q in plan['views']if q['row']==row and q['variant']=='refined');x,y,X,Y=q['crop'];cam.location=w(C[row]);cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler()
 s.render.border_min_x=x/2400;s.render.border_max_x=X/2400;s.render.border_min_y=1-Y/1400;s.render.border_max_y=1-y/1400
 bpy.context.view_layer.update();s.render.filepath=str(O/f'east-tower{row}-selected-driver-private.png');now=time.time();bpy.ops.render.render(write_still=True);rep['driverTests'].append({'row':row,'station':float((C[row]-C[64])@A[0]),'seconds':time.time()-now})
s.render.use_border=s.render.use_crop_to_border=False;s.render.resolution_x=1000;s.render.resolution_y=700;s.render.resolution_percentage=72;cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=26
axis=C[65]-C[63];axis[1]=0;axis/=np.linalg.norm(axis)
for j,pt in enumerate([C[64].copy(),C[64]+4*axis]):
 deps=bpy.context.evaluated_depsgraph_get();heights=[];names=[]
 for du,dv in [(0,0),(.28,0),(-.28,0),(0,.28),(0,-.28)]:
  origin=w(pt);origin.x+=du;origin.y+=dv;origin.z+=3
  hit,loc,normal,idx,obj,m=s.ray_cast(deps,origin,Vector((0,0,-1)),distance=15)
  if hit and normal.z>.55 and loc.z<pt[1]-1:heights.append(loc.z);names.append(obj.name)
 assert len(heights)>=3
 ground=float(np.median(heights));cam.location=w(pt);cam.location.z=ground+1.65;cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler()
 bpy.context.view_layer.update();s.render.filepath=str(O/f'east-shanghai-tower-selected-walk{j}-private.png')
 if (O/f'east-shanghai-tower-selected-walk{j}-private.png').exists() and '--resume' in sys.argv:rep['walks'].append({'index':j,'ground':ground,'eyeHeight':1.65,'groundHits':names,'verifiedPriorRun':True});continue
 t=time.time();bpy.ops.render.render(write_still=True);rep['walks'].append({'index':j,'ground':ground,'eyeHeight':1.65,'groundHits':names,'seconds':time.time()-t})
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,val in settings.items():setattr(s.render,k,val)
for k,val in cycles.items():setattr(s.cycles,k,val)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
s['1971 selected Shanghai Tower']='Architect-informed, fitted upper silhouette and crown, smooth 198.58m lower transition, actual native dusk angular color; unseen surfaces inferred. Not yet synchronized into modes.'
bpy.ops.file.pack_all();target=O/'signal-dusk-stairwell-shanghai-tower-selected-1971.blend';bpy.ops.wm.save_as_mainfile(filepath=str(target));rep['saved']=target.name;(O/'east-shanghai-tower-selection-public.json').write_text(json.dumps(rep,indent=2))
