"""Physical test of source-envelope gallery in restored shared scene.
Aerial city context is incomplete. No claim of surveyed interior or
matching photograph. No renderer-local skybox or new source photo.
"""
import bpy,json,math,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'journey-expansion-1493/pearl-gallery-1498';o=d/'actual-1499';o.mkdir(exist_ok=True);D=json.load(open(d/'pearl-gallery-1498-public.json'));A=np.load(d/'pearl-gallery-1498-mesh.npz');s=bpy.context.scene
def mat(name,col,rough,metal=0.,trans=0.):
 m=bpy.data.materials.new('1499 '+name);m.use_nodes=True;q=m.node_tree.nodes.get('Principled BSDF');q.inputs['Base Color'].default_value=(*col,1);q.inputs['Roughness'].default_value=rough;q.inputs['Metallic'].default_value=metal;q.inputs['Transmission Weight'].default_value=trans;q.inputs['IOR'].default_value=1.52;return m
mats=[mat('floor laminated glass',(.88,.96,.98),.024,trans=1),mat('perimeter glass',(.95,.98,.99),.018,trans=1),mat('painted steel',(.055,.083,.11),.31,.45),mat('black rail',(.025,.026,.027),.25,.55),mat('inner opaque stone',(.25,.27,.28),.46),mat('inferred ceiling',(.38,.40,.41),.52)]
V=A['V'];xyz=np.stack([V[:,0],-V[:,2],V[:,1]],1);me=bpy.data.meshes.new('1499 gallery mesh');me.from_pydata(xyz.tolist(),[],A['F'].tolist());me.update()
for m in mats:me.materials.append(m)
me.polygons.foreach_set('material_index',A['M']);ob=bpy.data.objects.new('1499 gallery',me);s.collection.objects.link(ob)
bpy.context.view_layer.objects.active=ob;ob.select_set(True);bpy.ops.object.mode_set(mode='EDIT');bpy.ops.mesh.select_all(action='SELECT');bpy.ops.mesh.normals_make_consistent(inside=False);bpy.ops.object.mode_set(mode='OBJECT');ob.select_set(False)
# Shared physical city, hide explicitly camera-local distant layers and
# anonymous crowds. Day overcast lighting is illustrative; no measured
# lighting at gallery height yet.
hidden=[]
for q in bpy.data.objects:
 if q.name.startswith(('fixed source-material far skyline','fixed longitudinal city','clipped geographic longitudinal','measured gap surface','521 local distant proxy','527 ','804 ','synthetic visitor','crowd CC0','scanned visitor','HSRD visitor','HSRD LOD1 visitor','Crowd ')):
  q.hide_render=True;hidden.append(q.name)
 if q.type=='LIGHT':q.hide_render=True
w=bpy.data.worlds.new('1499 illustrative overcast physical sky');w.use_nodes=True;w.node_tree.nodes.get('Background').inputs[0].default_value=(.63,.74,.88,1);w.node_tree.nodes.get('Background').inputs[1].default_value=.9;s.world=w
s.render.engine='CYCLES';s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.055;s.cycles.max_bounces=10;s.cycles.transmission_bounces=6;s.render.resolution_x=768;s.render.resolution_y=576;s.render.resolution_percentage=100;s.render.use_persistent_data=False
if hasattr(s.cycles,'use_light_tree'):s.cycles.use_light_tree=False
s.view_settings.view_transform='Standard';s.render.image_settings.file_format='PNG';axis=np.array(D['existingMeasuredAxisXZ']);floor=D['provisionalWorldFloorYM'];r=(D['innerRadiusM']+D['outerRadiusM'])/2
def world(v):return Vector((v[0],-v[2],v[1]))
results=[]
for key,theta,radial,dy in [('glass-down-west-day',math.pi,-1.,-2.65),('gallery-west-day',math.pi,1.,-.2)]:
 C=np.array([axis[0]+r*math.cos(theta),floor+1.65,axis[1]+r*math.sin(theta)]);fw=np.array([radial*math.cos(theta),dy,radial*math.sin(theta)]);fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(78)/2));cam.data.shift_x=cam.data.shift_y=0;cam.data.clip_end=10000;bpy.context.view_layer.update()
 dg=bpy.context.evaluated_depsgraph_get();hit,pt,_,_,obj,_=s.ray_cast(dg,world(C),world(fw),distance=5000);f=o/(key+'.png');t=time.time();s.render.filepath=str(f);bpy.ops.render.render(write_still=True);assert f.stat().st_size>5000
 q={'case':key,'actual':True,'cameraWorldM':C.tolist(),'centerRayFirstHit':obj.name if hit else None,'seconds':time.time()-t,'hiddenCameraLocalObjects':len(hidden),'limits':'Actual mesh and existing shared-city render with illustrative overcast. Existing terrain and tower details are incomplete; exact access and current gallery materials not verified.'};results.append(q);(o/(key+'-report.json')).write_text(json.dumps(q,indent=2));print('1499 actual',q,flush=True)
(o/'report-1499-public.json').write_text(json.dumps(results,indent=2))
