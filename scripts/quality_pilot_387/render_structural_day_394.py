"""Actual Cycles render of the GPS-constrained fixed daylight candidate.
This remains a candidate, not the integrated route deliverable."""
from pathlib import Path
import bpy,numpy as np
root=Path.cwd();out=root/'quality-pilot-387';scene=bpy.context.scene
src=bpy.data.objects['fixed source-material far skyline depth mesh'];mat=src.data.materials[0]
q=np.load(out/'native-day-structural/day-2-mesh.npz');a=bpy.data.meshes.new('GPS-constrained native daylight geometry');P=q['positions'];B=np.stack([P[:,0],-P[:,2],P[:,1]],-1);a.from_pydata(B.tolist(),[],q['triangles'].tolist());a.update();o=bpy.data.objects.new(src.name+' daylight',a);bpy.context.collection.objects.link(o);a.materials.append(mat)
u=a.uv_layers.new(name='UVMap');idx=np.empty(len(a.loops),'i4');a.loops.foreach_get('vertex_index',idx);u.data.foreach_set('uv',q['uv'][idx].astype('f4').ravel())
bpy.data.objects.remove(src,do_unlink=True);o.name='fixed source-material far skyline depth mesh'
# Do not pass dusk-only longitudinal RGB off as daytime appearance.
for x in bpy.data.objects:
 if x.name.startswith('fixed longitudinal city'):x.hide_render=True
s=(out/'render_benchmark.py').read_text().replace("name=f'final-","name=f'structural394-").replace('benchmark-render-report.json','benchmark-structural394-report.json').replace("fn=out/'skyline-anchor'/f'skyline-{mode}-private.png'","fn=out/'native-day-gps/day-2-color.png'").replace('768,40','512,24')
# Only daytime case; no changes to selected dusk or night model.
exec(compile(s,str(out/'render_benchmark.py'),'exec'))
