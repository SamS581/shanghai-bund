"""Actual daylight physical local Greenway candidate north of Dongchang.
Single licensed 2024 photograph, provisional EXIF registration. Render
source nominal and translated walking viewpoint with shared mapped city.
No photographic pixels used, no exact unidentified building or route
continuity claim. Candidate backing is not surveyed terrain."""
import bpy,bmesh,json,math,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_elevated_city_gallery_1512.py').read_text();exec(compile(src.split('# Reuse exact prior camera')[0],'shared_city_1512','exec'));J=p/'journey-expansion-1493';D=J/'pudong-greenway-physical-1575';O=D/'actual-1587';O.mkdir(exist_ok=True);a=json.load(open(D/'greenway-public.json'));A=np.load(D/'photo-ground-candidate.npz');bpy.data.objects['1499 gallery'].hide_render=True
mats=[]
for i,q in enumerate(a['materials']):
 m=basic('1587 Greenway '+q['name'],tuple(q['rgb']),q['roughness'],q.get('metallic',0));N=m.node_tree.nodes;L=m.node_tree.links;B=N.get('Principled BSDF')
 if i in [0,1,2,3,4,7,10]:
  g=N.new('ShaderNodeNewGeometry');t=N.new('ShaderNodeTexNoise');t.inputs['Scale'].default_value=30 if i in [0,1,7,10]else 8.;t.inputs['Detail'].default_value=3;L.new(g.outputs['Position'],t.inputs['Vector']);mx=N.new('ShaderNodeMixRGB');L.new(t.outputs['Fac'],mx.inputs[0]);c=np.array(q['rgb']);mx.inputs[1].default_value=(*(c*.65),1);mx.inputs[2].default_value=(*(np.minimum(c*1.17,1)),1);L.new(mx.outputs[0],B.inputs['Base Color']);bu=N.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.28;bu.inputs['Distance'].default_value=.018 if i in [0,1,7]else .045;L.new(t.outputs['Fac'],bu.inputs['Height']);L.new(bu.outputs[0],B.inputs['Normal'])
 if i==6:
  g=N.new('ShaderNodeTexCoord');t=N.new('ShaderNodeTexNoise');t.inputs['Scale'].default_value=26.;t.inputs['Detail'].default_value=2;L.new(g.outputs['Generated'],t.inputs['Vector']);mx=N.new('ShaderNodeMixRGB');L.new(t.outputs['Fac'],mx.inputs[0]);mx.inputs[1].default_value=(.25,.075,.045,1);mx.inputs[2].default_value=(.42,.16,.105,1);L.new(mx.outputs[0],B.inputs['Base Color'])
 mats.append(m)
V=A['vertices'];F=A['triangles'];M=A['material_ids'];me=bpy.data.meshes.new('1587 photo constrained local greenway');me.from_pydata(np.stack([V[:,0],-V[:,2],V[:,1]],1).tolist(),[],F.tolist());me.update()
for m in mats:me.materials.append(m)
me.polygons.foreach_set('material_index',M.astype('i4'));bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(me);bm.free();me.update();o0=bpy.data.objects.new('1587 photo-defined greenway experimental ground',me);s.collection.objects.link(o0)
# Lighting visually informed by overcast actual source, not calibrated.
sun=bpy.data.lights.new('1587 broad overcast sun','SUN');sun.energy=.75;sun.angle=math.radians(20);so=bpy.data.objects.new(sun.name,sun);s.collection.objects.link(so);so.rotation_euler=(.55,-.2,.15);w=s.world.node_tree.nodes.get('Background');w.inputs[0].default_value=(.76,.79,.81,1);w.inputs[1].default_value=.95
s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.055;s.render.resolution_x=768;s.render.resolution_y=432;s.render.resolution_percentage=100;s.render.use_persistent_data=False
heading=math.radians(a['photo']['trueHeadingDegrees']);pitch=math.radians(a['frame']['assumedPitchDeg']);fw=np.array([math.sin(heading)*math.cos(pitch),-math.sin(pitch),-math.cos(heading)*math.cos(pitch)]);cx,cz=a['frame']['cameraGlobalXZ'];C0=np.array([cx,a['frame']['assumedEyeY'],cz]);paths=np.array(a['photoCandidate']['candidateCenterlineXYZ']);i=int(np.argmin(abs(np.r_[0,np.cumsum(np.linalg.norm(np.diff(paths,axis=0),axis=1))]-5)))
# Actual candidate floor support audit; no verified external connection.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();counts={}
for v in paths[::4]:
 c=world(v);ray=Vector((0,0,-1));hit,pt,nn,j,obj,_=s.ray_cast(dg,c,ray,distance=3.0);name=obj.name if hit else 'no-hit';counts[name]=counts.get(name,0)+1
(O/'greenway-ray-audit-1587-public.json').write_text(json.dumps({'candidateSamples':len(paths[::4]),'firstHitCounts':counts,'limits':'Local photo candidate ray support; not registered actual route.'},indent=2))
rows=[];keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['source-nominal-day','translated-5m-day']
for key in keys:
 c=C0 if key=='source-nominal-day'else paths[i];forward=fw if key=='source-nominal-day'else (paths[min(i+15,len(paths)-1)]-c)+[0,-.10,0];forward=forward/np.linalg.norm(forward);cam=s.camera;cam.location=world(c);cam.rotation_euler=world(forward).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=28.;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=10000;s.render.filepath=str(O/(key+'.png'));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);row={'case':key,'actualRender':True,'cameraWorldM':c.tolist(),'seconds':time.time()-t,'sourceHeadingMeasured':a['photo']['trueHeadingDegrees'],'sourcePositionUncertaintyM':a['photo']['reportedHorizontalErrorM'],'limits':'Approximate photo-constrained local ground with physically authored details and generic mapped context. Single photo, uncertain registration/height, unidentified source low-rise background not reproduced, no route continuity claim.'};rows.append(row);(O/'report-1587-public.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
