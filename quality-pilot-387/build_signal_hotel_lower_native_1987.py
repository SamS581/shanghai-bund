"""Append the same source-constrained lower shaft geometry in each mode.
Existing corresponding upper photo material is copied; new actual historical
source is separately sampled. Preserve underlying physical building.
"""
import bpy,numpy as np,json,sys,hashlib
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];assert mode in ('day','night');s=bpy.context.scene;out={}
for f in ['9-10','10-11','11-0']:
 q=np.load(R/f'hotel-lower-plane-{f}-private.npz');v=q['physicalWorldVertices'];name=f"1760 fixed supported hotel wall [{f.replace('-',', ')}]";up=s.objects[name];m=up.data.materials[0].copy();m.name='1988 historical '+mode+' lower shaft '+f;t=next(n for n in m.node_tree.nodes if n.type=='TEX_IMAGE');t.image=bpy.data.images.load(str(R/f'hotel-lower-{mode}-{f}-private.png'));t.extension='CLIP'
 me=bpy.data.meshes.new('1988 coherent lower shaft '+f);me.from_pydata(v.tolist(),[],[(0,1,2,3)]);me.update();uv=me.uv_layers.new(name='Native source UV')
 for i,xy in enumerate([(0,0),(1,0),(1,1),(0,1)]):uv.data[i].uv=xy
 me.materials.append(m);o=bpy.data.objects.new('1988 exact physical aligned lower shaft appearance '+f,me);s.collection.objects.link(o);out[f]={'vertices':4,'worldGeometrySHA256':hashlib.sha256(np.array([o.matrix_world@a.co for a in me.vertices],dtype='<f4').tobytes()).hexdigest()}
(R/f'hotel-lower-{mode}-build-public.json').write_text(json.dumps({'limits':'Same underlying extrapolated shaft plane with actual physical vertex support, separate bounded historic day/night photo appearance. No present photometry.','mode':mode,'faces':out},indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-lower-hotel-1988-trial.blend'))
