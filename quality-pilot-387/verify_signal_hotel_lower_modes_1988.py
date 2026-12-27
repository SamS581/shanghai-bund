"""Reopen lower shaft day/night trials and compare three world-space meshes
and packed textures, preserving the exact existing upper geometry."""
import bpy,numpy as np,hashlib,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';out={}
for mode in ['day','night']:
 bpy.ops.wm.open_mainfile(filepath=str(R/f'signal-{mode}-lower-hotel-1988-trial.blend'))
 s=bpy.context.scene;records={}
 for f in ['9-10','10-11','11-0']:
  o=s.objects['1988 exact physical aligned lower shaft appearance '+f];p=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='<f4');q=np.load(R/f'hotel-lower-plane-{f}-private.npz')['physicalWorldVertices'];assert np.allclose(p,q,atol=.0002);im=next(n.image for n in o.data.materials[0].node_tree.nodes if n.type=='TEX_IMAGE');assert im.packed_file;assert not o.hide_render;records[f]={'geometrySHA256':hashlib.sha256(p.tobytes()).hexdigest(),'textureSize':list(im.size),'packed':True}
 out[mode]=records
assert {f:x['geometrySHA256']for f,x in out['day'].items()}=={f:x['geometrySHA256']for f,x in out['night'].items()}
(R/'hotel-lower-modes-reopen-public.json').write_text(json.dumps({'limits':'Exact shared lower planes; historical source appearance, not current photometry and no independent new lower geometry triangulation.','modes':out},indent=2));print('VERIFIED three exact lower plane hashes and all six packed images',flush=True)
