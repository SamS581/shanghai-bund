"""Actual offline physical nonrectangular mapped upper tower test.
The registered footprint replaces only its corresponding old mapped block,
keeps inferred mapped podium beneath visible measured region, and uses
self-occlusion-gated native UV material across the true sides.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-east-multiview-1958'
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];A=np.load(O/'east-training-triangulation-private.npz')['A'];f=A[2];s=bpy.context.scene;cam=s.camera
q=next(x for x in json.load(open(O/'east-registered-upper-footprints-public.json'))['objects']if x['landmark']=='bright-green');poly=np.array(q['transformedFootprintXZ']);mapped=np.array(q['mappedFootprintXZ']);bottom,top=q['visibleHeightRange'];center=poly.mean(0);R=np.linalg.norm(poly-center,axis=1).max()
def w(p):return Vector((p[0],-p[2],p[1]))
# side quads with continuous perimeter texture coordinate, subdivided at original footprint corners.
edges=np.roll(poly,-1,axis=0)-poly;length=np.linalg.norm(edges,axis=1);cum=np.r_[0,np.cumsum(length)];per=cum[-1];p=np.vstack([poly,poly[0]])
verts=[(x,-z,h)for h in [bottom,top]for x,z in p];uvs=np.array([(u,v)for v in [0,1]for u in cum/per],np.float32);N=len(p)
faces=[(i,i+N,i+N+1,i+1)for i in range(N-1)];mesh=bpy.data.meshes.new('1966 registered green native footprint upper skin');mesh.from_pydata(verts,[],faces);mesh.update()
uv=mesh.uv_layers.new(name='Fixed actual perimeter UV');ids=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',ids);uv.data.foreach_set('uv',uvs[ids].ravel())
o=bpy.data.objects.new('1966 registered green physical upper footprint',mesh);s.collection.objects.link(o)
mat=bpy.data.materials.new('1966 native green curved-rectangular facade material');mat.use_nodes=True;n=mat.node_tree.nodes;n.clear();L=mat.node_tree.links;a=n.new('ShaderNodeTexImage');b=n.new('ShaderNodeTexImage');mx=n.new('ShaderNodeMixRGB');L.new(a.outputs['Color'],mx.inputs[1]);L.new(b.outputs['Color'],mx.inputs[2]);em=n.new('ShaderNodeEmission');L.new(mx.outputs['Color'],em.inputs['Color']);out=n.new('ShaderNodeOutputMaterial');L.new(em.outputs[0],out.inputs['Surface']);mesh.materials.append(mat)
images=[bpy.data.images.load(str(O/f'east-bright-green-footprint-radiance{i}-private.png'))for i in range(4)];a.image=b.image=images[0];centers=np.array([q['centerPosition']for q in json.load(open(O/'east-bright-green-footprint-texture-public.json'))['angularGroups']]);axis=centers[-1]-centers[0];axis/=np.linalg.norm(axis);stations=centers@axis
def physical(name,c):
 m=bpy.data.materials.new(name);m.use_nodes=True;m.diffuse_color=(*c,1);m.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(*c,1);return m
def extrude(name,p,y0,y1,m):
 N=len(p);v=[(x,-z,h)for h in [y0,y1]for x,z in p];faces=[tuple(range(N-1,-1,-1)),tuple(range(N,N*2))]+[(i,(i+1)%N,(i+1)%N+N,i+N)for i in range(N)]
 mesh=bpy.data.meshes.new(name);mesh.from_pydata(v,[],faces);mesh.update();obj=bpy.data.objects.new(name,mesh);s.collection.objects.link(obj);mesh.materials.append(m);return obj
extrude('1966 inferred mapped footprint lower podium',mapped,-3.4,bottom,physical('1966 inferred green tower podium stone',(.12,.15,.13)))
extrude('1966 inferred upper roof cap',poly,top,top+1.5,physical('1966 inferred green tower narrow roof',(.13,.18,.15)))
old=bpy.data.objects.get(q['oldMappedObject']);assert old;old.hide_render=True
frag=bpy.data.objects.get('measured eastFacadeLandmarks');assert frag
# Limit duplicate cleanup to this one existing measured-landmark fragment mesh.
for slot in frag.material_slots:
 if not slot.material or not slot.material.use_nodes:continue
 m=slot.material.copy();slot.material=m;n=m.node_tree.nodes;l=m.node_tree.links;out=n.get('Material Output');orig=out.inputs['Surface'].links[0].from_socket
 pos=n.new('ShaderNodeNewGeometry').outputs['Position'];sep=n.new('ShaderNodeSeparateXYZ');l.new(pos,sep.inputs[0]);comb=n.new('ShaderNodeCombineXYZ');l.new(sep.outputs['X'],comb.inputs['X']);l.new(sep.outputs['Y'],comb.inputs['Y'])
 dist=n.new('ShaderNodeVectorMath');dist.operation='DISTANCE';l.new(comb.outputs[0],dist.inputs[0]);dist.inputs[1].default_value=(*[float(center[0]),float(-center[1])],0.)
 def mathnode(op,x,y):
  t=n.new('ShaderNodeMath');t.operation=op
  for k,v in enumerate([x,y]):
   if hasattr(v,'node'):l.new(v,t.inputs[k])
   else:t.inputs[k].default_value=float(v)
  return t.outputs[0]
 close=mathnode('LESS_THAN',dist.outputs['Value'],R+8);above=mathnode('GREATER_THAN',sep.outputs['Z'],bottom-2);below=mathnode('LESS_THAN',sep.outputs['Z'],top+20);mask=mathnode('MULTIPLY',close,mathnode('MULTIPLY',above,below));tr=n.new('ShaderNodeBsdfTransparent');mi=n.new('ShaderNodeMixShader');l.new(mask,mi.inputs[0]);l.new(orig,mi.inputs[1]);l.new(tr.outputs[0],mi.inputs[2]);l.new(mi.outputs[0],out.inputs['Surface'])
s.render.resolution_x=1200;s.render.resolution_y=700;s.render.resolution_percentage=75;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=0;cam.data.shift_y=(700*.78-350)/1200;cam.data.lens=36*675/1200;s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=0;s.render.border_max_x=1;s.render.border_min_y=1-564/700;s.render.border_max_y=1
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
rep={'limits':'Actual registered mapped physical footprint trial, upper visible facade from training-only silhouette and direct feature fit. Lower mapped podium and narrow lip inferred. Production not saved.','replacedMappedBlock':old.name,'upperSides':len(mesh.polygons),'views':[]}
for i in [45,60,73,85]:
 cam.location=w(C[i]);cam.rotation_euler=w(f).to_track_quat('-Z','Y').to_euler();v=float(C[i]@axis);k=int(np.clip(np.searchsorted(stations,v)-1,0,2));t=float(np.clip((v-stations[k])/(stations[k+1]-stations[k]),0,1));t=t*t*(3-2*t);a.image=images[k];b.image=images[k+1];mx.inputs[0].default_value=t
 bpy.context.view_layer.update();p=world_to_camera_view(s,cam,w(C[i]+1000*f));assert abs(p.x-.5)<1e-4 and abs(p.y-.22)<1e-4
 s.render.filepath=str(O/f'east{i}-registered-bright-green-private.png');now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':i,'firstGroup':k,'mix':t,'seconds':time.time()-now});(O/'east-bright-green-footprint-render-public.json').write_text(json.dumps(rep,indent=2))
