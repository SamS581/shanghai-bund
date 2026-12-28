"""Swap only source-correlated tower texture images to original panorama bake.
Preserve all selected original mesh, UV, physical materials and lighting.
No new geometry, new source content or changes to any other object."""
import bpy,numpy as np,hashlib,sys,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];o=bpy.data.objects['2004 measured missing distant landward tower'];m=o.data;D=json.loads((R/'missing-landward-tower-geometric-panels-private.json').read_text());P=R/'missing-landward-tower-direct-native-textures-private';count=0
for j,role in enumerate(D['roles']):
 if role!='visible':continue
 mat=m.materials[j];ns=[n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE'and n.image];assert len(ns)==1
 tex=ns[0];im=bpy.data.images.load(str(P/f'panel{j}.png'),check_existing=False);im.colorspace_settings.name=tex.image.colorspace_settings.name;im.pack();tex.image=im;count+=1
V=np.array([tuple(v.co)for v in m.vertices],dtype='<f4');L=np.array([q.vertex_index for q in m.loops],dtype='<i4');UV=np.array([tuple(u.uv)for u in m.uv_layers.active.data],dtype='<f4');report={'mode':mode,'replacedImages':count,'worldGeometryAndOriginalUVSHA256':hashlib.sha256(V.tobytes()+L.tobytes()+UV.tobytes()).hexdigest(),'limits':'Direct original spherical image samples replace intermediate perspective samples, fixed mesh, UV and shader unchanged.'};print(report,flush=True);(R/f'missing-landward-tower-direct-native-material-{mode}-public.json').write_text(json.dumps(report,indent=2));bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-missing-landward-tower-direct-native-2004-trial.blend'),compress=False)
