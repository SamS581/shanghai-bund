"""Compare CP955, first architect-informed upper shell, and refined crown +
earlier continuous lower connection in the same four NEW whole-photo source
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
first=shell('designed');new=shell('refined')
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
frag=bpy.data.objects['measured upperLandmarks'];lower=bpy.data.objects['Shanghai Tower physical lower shell'];gate1=make_gate(frag,308.5,True);gate2=make_gate(frag,new['join']-.05,True);gateLower=make_gate(lower,new['join']-.05,False)
def setup(pos,variant):
 for kind,data in [('designed',first),('refined',new)]:
  data['ob'].hide_render=data['roof'].hide_render=(variant!=kind)
  q=float((pos-C[64])@A[0]);anc=data['anchors'];k=int(np.clip(np.searchsorted(anc,q)-1,0,2));t=float(np.clip((q-anc[k])/(anc[k+1]-anc[k]),0,1));t=t*t*(3-2*t);data['a'].image=data['images'][k];data['b'].image=data['images'][k+1];data['mix'].inputs[0].default_value=t
 for i,orig,mm in gate1:frag.material_slots[i].material=orig if variant=='prior' else mm if variant=='designed' else gate2[i][2]
 for i,orig,mm in gateLower:lower.material_slots[i].material=mm if variant=='refined' else orig
s.render.resolution_x=2400;s.render.resolution_y=1400;s.render.resolution_percentage=100;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=0;cam.data.shift_y=(1400*.78-700)/2400;cam.data.lens=36*1350/2400;s.render.use_border=True;s.render.use_crop_to_border=True
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
rep={'limits':'Native actual whole-photo reserves, all three variants share same crop from fixed refined geometry. Refined lower shell transitions over 100m from actual old 198.58m ring; crown full contour fit; original lower source projection gated above join. No production save.','lowerJoinM':new['join'],'views':[]}
for row in [52,64,70,82]:
 cam.location=w(C[row]);cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler();co=(new['P'].reshape(-1,3)-C[row])@A.T;pix=co[:,:2]/co[:,2,None]*1350+[1200-.5,1092-.5]
 x,y=np.maximum(np.floor(pix.min(0)-38).astype(int),0);X,Y=np.minimum(np.ceil(pix.max(0)+38).astype(int),[2400,1400]);crop=[int(q)for q in [x,y,X,Y]]
 s.render.border_min_x=x/2400;s.render.border_max_x=X/2400;s.render.border_min_y=1-Y/1400;s.render.border_max_y=1-y/1400
 for variant in ['prior','designed','refined']:
  setup(C[row],variant);bpy.context.view_layer.update();s.render.filepath=str(O/f'east-tower{row}-refine-{variant}-private.png');now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':row,'variant':variant,'crop':crop,'seconds':time.time()-now});(O/'east-shanghai-tower-refined-render-public.json').write_text(json.dumps(rep,indent=2))
