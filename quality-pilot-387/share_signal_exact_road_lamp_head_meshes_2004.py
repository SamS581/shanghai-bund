"""Normalize four generated rounded shade meshes to the exact dusk source
mesh and transform, preserving the receiver mode's original materials and
local lights. Existing 22 other physical parts remain unchanged."""
import bpy,sys,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];assert mode in ('day','night')
names=[f'2004 source-confirmed streetlight {k} {s}'for k in ('A','B')for s in ('measured head diffuser','oval lamp housing')];old={n:bpy.data.objects[n]for n in names}
with bpy.data.libraries.load(str(R/'signal-dusk-confirmed-road-lamps-2004-trial.blend'),link=False)as(src,dst):
 assert all(n in src.objects for n in names);dst.objects=list(names)
for n,source in zip(names,dst.objects):
 o=old[n];assert source and source.type=='MESH' and o.type=='MESH';materials=list(o.data.materials);assert len(materials)==1
 o.data=source.data;o.location=source.location.copy();o.rotation_mode=source.rotation_mode;o.rotation_euler=source.rotation_euler.copy();o.scale=source.scale.copy();o.data.materials.clear()
 for m in materials:o.data.materials.append(m)
 bpy.data.objects.remove(source,do_unlink=True)
print({'mode':mode,'exactCopiedHeadMeshes':len(names),'existingModeMaterialsPreserved':True,'modeLightUnchanged':True},flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-confirmed-road-lamps-exact-2004-trial.blend'),compress=False)
