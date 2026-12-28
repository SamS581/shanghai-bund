"""Save a separately validated physical candidate, never mutate the selected
input. Report exact world mesh and UV hashes before cross-mode selection."""
import bpy,runpy,hashlib,numpy as np,json,sys
from pathlib import Path
from mathutils import Vector
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';mode,out=sys.argv[-2:]
assert mode in ('day','dusk','night')
s=bpy.context.scene
rep=runpy.run_path(str(root/'build_signal_mid_balcony_continuous_edge_2004.py'))['build_edge']()
names=['1656 upper path scoped to fitted landward edge','1651 retaining edges and inferred non-notch guard','2004 C-D measured straight guard diagnostic','2004 curved mid balcony front guard diagnostic','2004 sloping rear panel diagnostic','2004 source rectified rear panel sign diagnostic','2004 inferred connected right lamp stone plinth diagnostic','2004 source right lantern diagnostic','2004 right plinth continuous masonry receiver diagnostic','2004 source-observed red scenic lifebuoy diagnostic','2004 inferred C inlet guard join diagnostic','2004 inferred right stone plinth guard join diagnostic','2004 inferred local curved retaining edge diagnostic']
H={}
for name in names:
 o=bpy.data.objects[name];m=o.data;v=np.array([tuple(o.matrix_world@x.co)for x in m.vertices],dtype='<f4');f=np.array([k for x in m.polygons for k in x.vertices],dtype='<i4');sizes=np.array([len(x.vertices)for x in m.polygons],dtype='<i4');uv=[np.array([tuple(q.uv)for q in l.data],dtype='<f4').tobytes() for l in m.uv_layers]
 H[name]={'vertices':len(v),'faces':len(m.polygons),'worldGeometrySHA256':hashlib.sha256(v.tobytes()+sizes.tobytes()+f.tobytes()).hexdigest(),'uvSHA256':hashlib.sha256(b''.join(uv)).hexdigest()}
# Visual light inventory around right source fixture; no energy or light
# added by this checkpoint unless separately validated in a later trial.
fit=json.loads((R/'mid-right-lamp-native-fit-private.json').read_text());q=fit['points']['top'];p=Vector((q[0],-q[2],q[1]));lights=[]
for o in s.objects:
 if o.type=='LIGHT' and not o.hide_render:
  d=(o.matrix_world.translation-p).length
  if d<25:lights.append(dict(name=o.name,type=o.data.type,distanceM=d,modeledEnergy=float(o.data.energy)))
rep.update(mode=mode,physicalObjects=H,localLightInventory=lights)
(R/f'continuous-edge-{mode}-private.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep),flush=True)
out=Path(out);assert out.name.endswith('-trial.blend');bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(out),compress=False)
