"""Share selected actual lower-canopy mesh unchanged across lighting modes.
Use receiver's own existing mature leaf material palette, not dusk lighting.
Verify world geometry hash and no duplicate foliage before save."""
import bpy,numpy as np,json,sys,hashlib
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-2];source=sys.argv[-1];assert mode in ('day','night');name='2004 source-supported lower mature canopy leaf fill';assert name not in bpy.data.objects
with bpy.data.libraries.load(str(R/source),link=False)as(src,dst):
 assert name in src.objects;dst.objects=[name]
o=dst.objects[0];bpy.context.scene.collection.objects.link(o);m=o.data;palette=[m for m in bpy.data.objects['1675 observed mature roadside canopy hull foliage'].data.materials if m and m.use_nodes];assert len(palette)==len(m.materials),(len(palette),len(m.materials))
for i,mat in enumerate(palette):m.materials[i]=mat
V=np.array([tuple(o.matrix_world@v.co)for v in m.vertices],dtype='<f4');F=np.array([tuple(p.vertices)for p in m.polygons],dtype='<i4');sha=hashlib.sha256(V.tobytes()+F.tobytes()).hexdigest();rep={'mode':mode,'faces':len(F),'vertices':len(V),'worldGeometrySHA256':sha,'modePaletteSlots':len(palette),'limits':'Exact shared physical leaf mesh, same positions and topology; existing receiver mode palette. No new exact botanical measurements.'};print(rep,flush=True);(R/f'mature-landward-lower-canopy-crossmode-{mode}-public.json').write_text(json.dumps(rep,indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-mature-lower-canopy-shared-2004-trial.blend'),compress=False)
