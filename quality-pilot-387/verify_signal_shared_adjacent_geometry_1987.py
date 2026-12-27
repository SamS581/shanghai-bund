"""Reopen three selected lighting scenes and compare all shared roadside meshes."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def h(o):
 a=np.empty(len(o.data.vertices)*3,np.float32);o.data.vertices.foreach_get('co',a);M=np.array(o.matrix_world);v=np.ascontiguousarray(a.reshape(-1,3)@M[:3,:3].T+M[:3,3],dtype='<f4');f=np.empty(len(o.data.loops),np.int32);o.data.loops.foreach_get('vertex_index',f);return hashlib.sha256(v.tobytes()+f.astype('<i4').tobytes()).hexdigest()
out={}
for mode in ['day','dusk','night']:
 bpy.ops.wm.open_mainfile(filepath=str(R/f'signal-{mode}-adjacent-shared-1986-selected.blend'))
 expected=json.load(open(R/f'roadside-adjacent-shared-{mode}-public.json'))['sharedGeometryHashes']
 actual={name:h(bpy.context.scene.objects[name])for name in expected}
 assert actual==expected and len(expected)==20
 assert all(not bpy.context.scene.objects[name].hide_render for name in expected)
 lights={x.name:x.data.energy for x in bpy.context.scene.objects if x.type=='LIGHT' and x.name.startswith(('1983 far_left_warm ','1983 mid_canopy_warm ','1983 right_road_warm '))}
 out[mode]={'meshes':len(actual),'hashes':actual,'modeLampEnergyW':lights}
 assert len(lights)==3
assert out['day']['hashes']==out['dusk']['hashes']==out['night']['hashes']
(R/'roadside-adjacent-shared-reopen-public.json').write_text(json.dumps({'limits':'Identical geometry for twenty specific source-constrained roadside meshes only. Lamp wattages are inferred renderer settings, not site photometry. No claim of uniform geometry for entire city.','modes':out},indent=2));print('VERIFIED 20 shared meshes in all three reopened scenes',flush=True)
