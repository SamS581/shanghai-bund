"""Actual walking-eye daylight candidate of the 515m mapped Dongchang
elevated passage. Geometry anchored to OSM and engineering bounds,
inferred heights/materials/supports; no surveyed route or ferry access.
Do not instantiate unselected branching mesh or previous Greenway proxy."""
import bpy,bmesh,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_elevated_city_gallery_1512.py').read_text();exec(compile(src.split('# Reuse exact prior camera')[0],'shared_city_1512','exec'));J=p/'journey-expansion-1493';D=J/'dongchang-elevated-passage-candidate'/'engineering-profile-variant';O=D/'actual-1591';O.mkdir(exist_ok=True);a=json.load(open(D/'dongchang-passage-public.json'));bpy.data.objects['1499 gallery'].hide_render=True
mats=[]
for i,q in enumerate(a['materials']):
 m=basic('1591 passage '+q['name'],tuple(q['rgb']),q['roughness'],q.get('metallic',0));N=m.node_tree.nodes;L=m.node_tree.links;B=N.get('Principled BSDF')
 if i in (0,1,6,7,8,9,11):
  geo=N.new('ShaderNodeNewGeometry');noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=42 if i in (0,1,11) else 13;noise.inputs['Detail'].default_value=3;L.new(geo.outputs['Position'],noise.inputs['Vector']);mx=N.new('ShaderNodeMixRGB');L.new(noise.outputs['Fac'],mx.inputs[0]);c=np.array(q['rgb']);mx.inputs[1].default_value=(*(c*.76),1);mx.inputs[2].default_value=(*(np.minimum(c*1.09,1)),1);L.new(mx.outputs[0],B.inputs['Base Color']);bu=N.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.26;bu.inputs['Distance'].default_value=.014 if i in (0,1,11)else .035;L.new(noise.outputs['Fac'],bu.inputs['Height']);L.new(bu.outputs[0],B.inputs['Normal'])
 mats.append(m)
def imp(file,name):
 A=np.load(file);V=A['vertices'];F=A['triangles'];M=A['material_ids'];me=bpy.data.meshes.new(name);me.from_pydata(np.stack([V[:,0],-V[:,2],V[:,1]],1).tolist(),[],F.tolist());me.update()
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',M.astype('i4'));bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=bm.faces);bm.to_mesh(me);bm.free();me.update();ob=bpy.data.objects.new(name,me);s.collection.objects.link(ob);return ob
main=imp(D/'main-deck-mesh.npz','1591 mapped Dongchang elevated main candidate');stair=imp(D/'stair-1168223632-candidate.npz','1591 mapped access stair candidate')
sun=bpy.data.lights.new('1591 broad overcast sun','SUN');sun.energy=.8;sun.angle=math.radians(20);so=bpy.data.objects.new(sun.name,sun);s.collection.objects.link(so);so.rotation_euler=(.55,-.2,.15);w=s.world.node_tree.nodes.get('Background');w.inputs[0].default_value=(.76,.79,.81,1);w.inputs[1].default_value=.9
s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.055;s.render.resolution_x=768;s.render.resolution_y=432;s.render.resolution_percentage=100;s.render.use_persistent_data=False
B=np.load(D/'centerline-private-reference.npz');ST=B['station'];XZ=B['xz'];Y=B['Y'];rows=[]
def path(st):return np.array([np.interp(st,ST,XZ[:,0]),np.interp(st,ST,Y),np.interp(st,ST,XZ[:,1])])
# Actual scene support from nine walking-eye points; no claim of real grade.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();counts={}
for st in np.linspace(5,ST[-1]-5,9):
 c=world(path(st)+[0,1.65,0]);hit,pt,nn,j,obj,_=s.ray_cast(dg,c,Vector((0,0,-1)),distance=2.2);name=obj.name if hit else 'no-hit';counts[name]=counts.get(name,0)+1
(O/'scene-ray-audit-public.json').write_text(json.dumps({'candidateSamples':9,'firstHitCounts':counts,'limits':'Actual scene rays, model path only; real grade/access unverified.'},indent=2))
cases={'north-spiral-day':95.,'photo-area-day':217.,'terminal-approach-day':350.,'northbound-from-stairs-day':304.,'northbound-bridge-mid-day':255.}
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['northbound-from-stairs-day','northbound-bridge-mid-day','photo-area-day']
for key in keys:
 st=cases[key];C0=path(st)+[0,1.65,0];fw=path(max(0,st-13) if key.startswith('northbound') else min(st+13,ST[-1]))-path(st);fw[1]-=.12;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24.;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=10000;s.render.filepath=str(O/(key+'.png'));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);row={'case':key,'stationM':st,'actualRender':True,'cameraWorldM':C0.tolist(),'seconds':time.time()-t,'limits':'Actual physical mapped candidate with inferred heights and supports, generic context, unverified route junctions and no ferry entrance certification.'};rows.append(row);(O/'report-1591-public.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
