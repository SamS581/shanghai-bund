"""Exact selected dusk northern linked-tree positions in day/night.
Reuse existing physical prototype mesh data; hashes verify geometry and world matrices.
No new root inference, no static crowd change.
"""
import bpy,json,numpy as np,time,sys,hashlib
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-north-canopy-render-1947';O=J/'signal-north-canopy-modes-1949';O.mkdir(exist_ok=True);mode=sys.argv[-1];assert mode in ('day','night')
R=json.load(open(A/'north-canopy-instance-hashes-public.json'));S=json.load(open(J/'signal-night-calibrated-1934/night-manual-upperpath-public.json'));E=json.load(open(J/'signal-north-paving-1945/north-native-paving-public.json'));s=bpy.context.scene;c=s.camera
def h(m):
 v=np.empty(len(m.vertices)*3,dtype='<f4');m.vertices.foreach_get('co',v);f=np.empty(len(m.loops),dtype='<i4');m.loops.foreach_get('vertex_index',f);return hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
col=bpy.data.collections.new('1949 synchronized selected northern canopy');s.collection.children.link(col);rep={'mode':mode,'limits':'Exact source-bounded dusk tree transforms and shared original linked leaf/branch prototype meshes. Geometry parity verified, inferred root/crown morphology; no survey or matched daylight source color claim.','instances':[],'views':[]}
for q in R:
 assert bpy.data.objects.get(q['name'])is None;q0=bpy.data.objects[q['prototype']];assert h(q0.data)==q['geometrySHA256'];o=q0.copy();o.data=q0.data;o.name=q['name'];col.objects.link(o);assert not q['parent'];o.parent=None;o.rotation_mode=q['rotationMode'];o.location=q['location'];o.rotation_euler=q['rotationEuler'];o.rotation_quaternion=q['rotationQuaternion'];o.rotation_axis_angle=q['rotationAxisAngle'];o.scale=q['scale'];o.delta_location=q['deltaLocation'];o.delta_rotation_euler=q['deltaRotationEuler'];o.delta_rotation_quaternion=q['deltaRotationQuaternion'];o.delta_scale=q['deltaScale'];o.hide_render=False;o.hide_viewport=False;o.hide_set(False);rep['instances'].append(o)
bpy.context.view_layer.update()
for o,q in zip(rep['instances'],R):
 assert hashlib.sha256(np.asarray(o.matrix_world,dtype='<f4').tobytes()).hexdigest()==q['matrixSHA256']
rep['instances']=[{k:q[k]for k in ('name','prototype','geometrySHA256','matrixSHA256','faces')}for q in R]
def w(p):return Vector((p[0],-p[2],p[1]))
c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
def render(name):
 s.render.filepath=str(O/f'{mode}-{name}.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'actualSeconds':time.time()-t});(O/f'{mode}-north-canopy-public.json').write_text(json.dumps(rep,indent=2))
if mode=='night':
 q=next(x for x in S['poses']if x['role']=='reserve appearance');c.location=w(q['cameraCentreXYZ']);Q=np.asarray(q['worldToCamera']);M=np.array([[1,0,0],[0,0,-1],[0,1,0]]);c.rotation_euler=Matrix(np.column_stack([M@Q[0],-M@Q[1],-M@Q[2]])).to_euler();s.render.resolution_x=800;s.render.resolution_y=600;c.data.lens=36*q['focalAt1200']/1200;render('approx-source')
C=np.array(E['eyeXYZ']);target=C+np.array([-.50*25,.3,-.86*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050;render('walking-eye')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-north-canopy-1949.blend'))
