"""Export exact generated connecting wing geometry and append to existing
corrected facade triangles for all native photograph depth gates. Run
inside Blender: geometry setup from the same committed generator, no
heavy full-scene loading or rerendering."""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-west-physical-texture-1678'
# Same deterministic builder as 1679, but only its generated wing geometry.
ns={'__name__':'__main__'};src=(p/'render_signal_jinyan_adjoining_wing_1679.py').read_text().split('rep.update(')[0]
exec(compile(src,'1679 exact wing geometry setup','exec'),ns);o=ns['ob'];me=o.data;me.calc_loop_triangles();v=np.array([tuple(o.matrix_world@q.co)for q in me.vertices]);F=np.array([tuple(q.vertices)for q in me.loop_triangles]);world=v[F]
for i in(60,65,73):
 r=json.load(open(O/f'source{i}-corrected-west-depth-public.json'));basis=np.array(r['cameraBasisBlender']);c=np.array(r['cameraWorldBlender']);a=(world-c)@basis;good=a[:,:,2].min(1)>1.;a=a[good].astype('<f4')
 orig=np.fromfile(O/f'source{i}-corrected-west-triangles-private.f32','<f4').reshape(-1,3,3);q=np.concatenate((orig,a));q.tofile(O/f'source{i}-full-west-triangles-private.f32')
 r['actualWingTrianglesAdded']=len(a);r['combinedTriangles']=len(q);(O/f'source{i}-full-west-depth-public.json').write_text(json.dumps(r,indent=2));print(i,len(a),len(q))
