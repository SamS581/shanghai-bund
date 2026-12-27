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
s.render.resolution_x=2400;s.render.resolution_y=1400;s.render.resolution_percentage=100;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=0;cam.data.shift_y=(1400*.78-700)/2400;cam.data.lens=36*1350/2400;s.render.use_border=s.render.use_crop_to_border=True
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
rep={'limits':'Real physical portal aperture center ray passes unobstructed; upper bridge ray blocked. Source-specific actual dusk native UV data, lower shell interface preserved, only local old SWFC upper mesh gate. Four new whole-photo native source crops. Aperture taper refined from actual training area, not just its bounding rectangle. Reveal color inferred from median of actual non-sky aperture edge pixels across 13 training views, all geometry fixed. No production save.','inferredRevealRGB':[127,136,152],'portalCenterRayClear':True,'bridgeRayBlocked':True,'faces':len(mesh.polygons),'joinM':join,'views':[]}
def setup(pos):
 q=float((pos-C[64])@A[0]);k=int(np.clip(np.searchsorted(anchors,q)-1,0,2));t=float(np.clip((q-anchors[k])/(anchors[k+1]-anchors[k]),0,1));t=t*t*(3-2*t);a.image=images[k];b.image=images[k+1];mix.inputs[0].default_value=t
rows=[52,64,70,82];suffix=''
for row in rows:
 cam.location=w(C[row]);cam.rotation_euler=w(A[2]).to_track_quat('-Z','Y').to_euler()
 co=(P-C[row])@A.T;pix=co[:,:2]/co[:,2,None]*1350+[1200-.5,1092-.5];x,y=np.maximum(np.floor(pix.min(0)-42).astype(int),0);X,Y=np.minimum(np.ceil(pix.max(0)+42).astype(int),[2400,1400]);crop=[int(i)for i in [x,y,X,Y]]
 s.render.border_min_x=x/2400;s.render.border_max_x=X/2400;s.render.border_min_y=1-Y/1400;s.render.border_max_y=1-y/1400
 for variant in ['edge']:
  ob.hide_render=variant=='prior'
  for i,orig,mm in records:frag.material_slots[i].material=orig if variant=='prior' else mm
  setup(C[row]);bpy.context.view_layer.update();s.render.filepath=str(O/f'east-swfc{row}-refined-edge-private.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':row,'variant':variant,'crop':crop,'seconds':time.time()-t});(O/f'east-swfc-refined-edge-render-public.json').write_text(json.dumps(rep,indent=2))
