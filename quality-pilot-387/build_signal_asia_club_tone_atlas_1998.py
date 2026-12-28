"""Reversible dusk-only source-consensus texture trial. Existing model
geometry and untouched/unobserved prior atlas regions are preserved."""
import bpy,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.loads((R/'asia-club-training-camera-private.json').read_text());E=json.loads((R/'asia-club-native-atlas-public.json').read_text())['walls'];changed=[]
for g,a in D.items():
 if E[g]['threeViewConsensusTexels']<1000:continue
 m=bpy.data.materials[a['material']];n=next(x for x in m.node_tree.nodes if x.type=='TEX_IMAGE' and x.image);im=bpy.data.images.load(str(R/f'asia-club-wall{g}-tone-atlas-candidate-private.png'),check_existing=False);im.pack();n.image=im;changed.append(a['material'])
assert changed;print('Reversible source-informed detail-preserving tone candidate',changed,flush=True)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/'signal-dusk-asia-club-tone-atlas-1998-trial.blend'))
