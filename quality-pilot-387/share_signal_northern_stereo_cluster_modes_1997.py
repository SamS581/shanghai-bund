"""Append exact qualified cluster geometry into day/night lighting modes.
Reuse the corresponding pre-existing destination bark/leaf materials."""
import bpy,json,hashlib,numpy as np,sys,re
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;mode=sys.argv[-1];assert mode in ('day','night');existing={m.name:m for m in bpy.data.materials};names=['1997 source-supported lower canopy cluster inferred rooted bran','1997 source-supported lower canopy cluster folded leaf surfaces']
with bpy.data.libraries.load(str(R/'signal-dusk-northern-stereo-cluster-1997-trial.blend'),link=False) as (src,dst):
 assert all(n in src.objects for n in names);dst.objects=names
for o in dst.objects:
 s.collection.objects.link(o)
 for i,m in enumerate(o.data.materials):
  if m is None:continue
  name=m.name
  while name not in existing and re.search(r'\.\d{3}$',name):name=re.sub(r'\.\d{3}$','',name)
  assert name in existing,name;o.data.materials[i]=existing[name]
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-northern-stereo-cluster-1997-trial.blend'))
