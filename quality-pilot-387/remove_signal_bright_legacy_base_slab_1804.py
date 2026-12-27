"""Remove exact obsolete old rectangular shaft base cap exposed by eye-height ray picks."""
import bpy,bmesh,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-middle-plinth-base-fix-1804';O.mkdir(exist_ok=True);o=bpy.data.objects['1651 Bright source-consistent physical crown'];P=np.array(json.load(open(J/'signal-guangming-shaft-1778/shaft-outline-public.json'))['oldFootprintXZ']);rep={'limits':'Remove exact obsolete horizontal base cap of the pre-correction generic rectangular shaft; face match to old footprint and original material. No other building, podium or surrounding geometry removed. One actual 1.65m eye-height comparison.'}
bm=bmesh.new();bm.from_mesh(o.data);kill=[]
for f in bm.faces:
 pp=np.array([tuple(o.matrix_world@v.co)for v in f.verts])[:,[0,2,1]];pp[:,2]*=-1
 if max(abs(pp[:,1]-25))>.005:continue
 if 'Bright facade neutral warm gray stone' not in o.data.materials[f.material_index].name:continue
 if max(np.linalg.norm(pp[:,None,[0,2]]-P[None,:,:],axis=2).min(1))<.02:kill.append(f)
assert len(kill)==1,len(kill);rep['exactOldBaseTrianglesRemoved']=len(kill);bmesh.ops.delete(bm,geom=kill,context='FACES_ONLY');bm.to_mesh(o.data);bm.free();o.data.update()
s=bpy.context.scene;s.cycles.samples=36;s.cycles.adaptive_threshold=.10;s.render.filepath=str(O/'actual-eyeheight-base-fixed-private.png');t=time.time();bpy.ops.render.render(write_still=True);rep['actualSeconds']=time.time()-t;rep['eyeHeightM']=1.65
(O/'base-fix-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-middle-plinth-base-fixed-1804.blend'))
