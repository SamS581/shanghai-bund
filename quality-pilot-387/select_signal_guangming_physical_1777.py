"""Retain only stable physical podium relief; reject sparse, ghosted photo emission atlas."""
import bpy,json,time
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-guangming-physical-1777';O.mkdir(exist_ok=True)
names=[o.name for o in bpy.data.objects if o.name.startswith('1772 native podium wall ')]
for n in names:bpy.data.objects.remove(bpy.data.objects[n],do_unlink=True)
assert bpy.data.objects.get('1772 Guangming physical visible podium relief')
assert len(bpy.data.objects['1651 Bright source-consistent physical crown'].data.polygons)==41822
s=bpy.context.scene; s.cycles.use_denoising=False;s.cycles.samples=96;s.cycles.adaptive_threshold=.04;s.render.use_border=False;s.render.use_crop_to_border=False
# Existing translated view saved by the candidate render; do not use withheld photographic colors.
s.render.resolution_x=1152;s.render.resolution_y=1047;s.render.filepath=str(O/'translated-physical-private.png');t=time.time();bpy.ops.render.render(write_still=True)
rep={'limits':'Physical detail only; sparse atlas rejected due ghosted fragmented emitters. Selected for continuity of geometry, not lifelike accuracy yet. Original 41822 faces unchanged. High-sample translated view, not directly comparable to earlier raw image metrics.','deletedAtlasMeshes':names,'translatedRenderSeconds':time.time()-t}
(O/'physical-selection-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-guangming-physical-1777.blend'))
