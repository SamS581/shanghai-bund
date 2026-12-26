"""Standalone supplier-reference-informed B2 transfer hall visual candidate.
Not georegistered and not a verified connection to the observation floor.
Original procedural texture assets; no supplier photograph pixels embedded."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';D=p/'journey-expansion-1493/shanghai-118f-fixture-materials-candidate';O=D/'actual-1639-b2-hall';O.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene
matdesc=json.load(open(D/'materials-public.json'));mats=[]
for i in range(17):
 q=matdesc.get(str(i),{'name':'unused','baseColorLinear':[.15,.15,.15]});m=bpy.data.materials.new('1639 '+q['name']);m.use_nodes=True;N=m.node_tree.nodes;L=m.node_tree.links;b=N.get('Principled BSDF');b.inputs['Base Color'].default_value=(*q.get('baseColorLinear',[.35,.35,.35]),1);b.inputs['Metallic'].default_value=float(q['metallic'])if isinstance(q.get('metallic'),(int,float))else 0.;b.inputs['Roughness'].default_value=float(q['roughness'])if isinstance(q.get('roughness'),(int,float))else .43;uv=N.new('ShaderNodeTexCoord')
 def load(key,space):
  x=N.new('ShaderNodeTexImage');x.image=bpy.data.images.load(str(D/q[key]),check_existing=True);x.image.colorspace_settings.name=space;L.new(uv.outputs['UV'],x.inputs['Vector']);return x
 if q.get('albedo'):L.new(load('albedo','sRGB').outputs[0],b.inputs['Base Color'])
 if q.get('normal'):
  nm=N.new('ShaderNodeNormalMap');nm.inputs['Strength'].default_value=.65;L.new(load('normal','Non-Color').outputs[0],nm.inputs['Color']);L.new(nm.outputs[0],b.inputs['Normal'])
 if q.get('emission'):
  L.new(load('emission','sRGB').outputs[0],b.inputs['Emission Color']);b.inputs['Emission Strength'].default_value=q.get('emissionStrength',.5)
 elif q.get('emissionStrength'):b.inputs['Emission Color'].default_value=(*q.get('baseColorLinear',[.15,.15,.15]),1);b.inputs['Emission Strength'].default_value=q['emissionStrength']
 mats.append(m)
def world(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
key='b2';a=np.load(D/'b2-local-module.npz');V=a['vertices'];F=a['triangles'];M=a['material_ids'];U=a['vertex_uv'];me=bpy.data.meshes.new('1639 B2 typological local hall');me.from_pydata([tuple(world(v))for v in V],[],F.tolist());me.update()
for m in mats:me.materials.append(m)
me.polygons.foreach_set('material_index',M.astype('i4'));uv=me.uv_layers.new(name='1639 authored UV');uv.data.foreach_set('uv',U[F].astype('f4').ravel());ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob)
# Recessed light ring has plausible warm-neutral supplementary light.
for x in [-3.2,-1.6,0.,1.6,3.2]:
 for z in [1.05,3.9]:
  l=bpy.data.lights.new('B2 estimated recessed light','AREA');l.energy=24.;l.color=(1,.91,.79);l.shape='DISK';l.size=.15;o=bpy.data.objects.new(l.name,l);s.collection.objects.link(o);o.location=world([x,3.16,z]);o.rotation_euler=(0.,0.,0.)
# Turned away open side remains a reference boundary. A soft area
# approximates bounced light from the unmodeled adjoining lobby, not geometry.
l=bpy.data.lights.new('approximate adjoining lobby bounce','AREA');l.energy=95.;l.color=(.79,.87,1.);l.shape='RECTANGLE';l.size=6.0;l.size_y=2.0;o=bpy.data.objects.new(l.name,l);s.collection.objects.link(o);o.location=world([0,1.8,5.35]);o.rotation_euler=world([0,0,-1]).to_track_quat('-Z','Y').to_euler()
# Verify actual hall floor under a set of candidate interior eye positions.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();rays=[]
for x in np.linspace(-3.8,3.8,17):
 for z in np.linspace(.5,4.8,12):
  hit,pt,nn,i,ob0,_=s.ray_cast(dg,world([x,1.65,z]),Vector((0,0,-1)),distance=2.0);rays.append({'x':float(x),'z':float(z),'floorHit':bool(hit and ob0.name==ob.name and abs(pt.z)<.025)})
camd=bpy.data.cameras.new('1639 illustrative eye');cam=bpy.data.objects.new(camd.name,camd);s.collection.objects.link(cam);s.camera=cam;camd.lens=26.;camd.sensor_width=36.;camd.clip_end=100.;camd.sensor_fit='HORIZONTAL';s.render.engine='CYCLES';s.cycles.samples=64;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.025;s.render.resolution_x=960;s.render.resolution_y=640;s.render.resolution_percentage=100;s.world=bpy.data.worlds.new('low indoor background');s.world.use_nodes=True;s.world.node_tree.nodes.get('Background').inputs[0].default_value=(.025,.03,.04,1);s.world.node_tree.nodes.get('Background').inputs[1].default_value=.4
cases={'wide-hall-eye':([0,1.65,4.55],[0,1.28,.0]),'open-cabin-threshold':([.30,1.65,2.3],[0,1.20,-.6])};rows=[];rep={'moduleTriangles':len(F),'floorSamplePass':sum(x['floorHit']for x in rays),'floorSampleTotal':len(rays),'rays':rays,'limits':'Separate local metric typology; no verified as-built dimensions, current appearance, elevator operation or public route. Lights/materials inferred from supplier visual references and original authored PBR. Open side not a connected walk.'}
for key,(C,target)in cases.items():
 cam.location=world(C);cam.rotation_euler=(world(target)-cam.location).to_track_quat('-Z','Y').to_euler();s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'key':key,'cameraLocalM':C,'actualRender':True,'seconds':time.time()-t});rep['renders']=rows;(O/'b2-hall-actual-public.json').write_text(json.dumps(rep,indent=2))
