"""All-position physical night lights. The original lights were inside opaque
shades and only existed for one pilot interval; place diffuse emitters just
below the actual modeled shade of every measured fixture."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';lights=[];shades=[o for o in bpy.data.objects if o.type=='MESH' and o.name.startswith('luminous lamp shade')]
for o in list(bpy.data.objects):
 if o.type=='LIGHT' and o.name.startswith('lamp light'):bpy.data.objects.remove(o,do_unlink=True)
for sh in shades:
 bounds=np.asarray([(sh.matrix_world@Vector(q))[:] for q in sh.bound_box]);center=bounds.mean(0);zmin=bounds[:,2].min()
 # Point located beneath the luminous opal glass, not trapped in solid mesh.
 ld=bpy.data.lights.new('warm external diffuser',type='POINT');ld.color=(1.0,.76,.50);ld.energy=72.;ld.shadow_soft_size=.22
 lo=bpy.data.objects.new('lamp light external',ld);bpy.context.collection.objects.link(lo);lo.location=(center[0]-.095,center[1],zmin-.075);lights.append([float(v) for v in lo.location])
rep={'fixtureCount':len(shades),'workingExternalLights':len(lights),'formerCoverage':'pilot interval z180–270m only, interior light obstructed by opaque glass','physicalImprovement':'soft emitters beneath real modeled opal shades, full route. Luminous intensity estimated; no claim photometric survey.'};(p/'light400-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-400-lighted.blend'))
s=(p/'render_fullroute_398.py').read_text().replace("name=f'route398-","name=f'light400-").replace("benchmark-route398-report.json","benchmark-light400-report.json").replace("lighting(mode)","lighting(mode)\n for lo in bpy.data.objects:\n  if lo.type=='LIGHT' and lo.name.startswith('lamp light external'):lo.data.energy=0 if mode=='day' else 68 if mode=='night' else 15").replace('scene.cycles.samples=20','scene.cycles.samples=24')
exec(compile(s,str(p/'render_fullroute_398.py'),'exec'))
