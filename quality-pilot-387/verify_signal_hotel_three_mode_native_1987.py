"""Reopen selected local day, dusk and night geometry. Ensure hotel physical
mesh, three shaft and three crown planes are geometrically identical.
Historical daylight source layers and separate current sign are packed.
"""
import bpy,numpy as np,json,hashlib
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def h(o):
 a=np.empty(len(o.data.vertices)*3,np.float32);o.data.vertices.foreach_get('co',a);M=np.array(o.matrix_world);p=np.ascontiguousarray(a.reshape(-1,3)@M[:3,:3].T+M[:3,3],dtype='<f4');f=np.empty(len(o.data.loops),np.int32);o.data.loops.foreach_get('vertex_index',f);return hashlib.sha256(p.tobytes()+f.astype('<i4').tobytes()).hexdigest()
def target(n):return n.startswith(('1759 Oriental Hotel native geometry constrained exterior','1760 fixed supported hotel wall','1986 actual upper crown native face'))
out={}
for mode,f in [('day','signal-day-native-hotel-1987-selected.blend'),('dusk','signal-dusk-adjacent-shared-1986-selected.blend'),('night','signal-night-native-hotel-1987-selected.blend')]:
 bpy.ops.wm.open_mainfile(filepath=str(R/f));o=bpy.context.scene.objects;v={x.name:h(x)for x in o if target(x.name)};assert len(v)==7
 physical=o['1759 Oriental Hotel native geometry constrained exterior'];p=np.array([physical.matrix_world@v.co for v in physical.data.vertices]);assert np.allclose(p,np.load(R/'hotel-roof-anchored-hotel-physical-private.npz')['newVertices'],atol=.0002)
 out[mode]={'meshHashes':v,'physicalVertices':len(p)}
 if mode in ('day','night'):
  mats=[x.data.materials[0]for x in o if x.name.startswith(('1760 fixed supported hotel wall','1986 actual upper crown native face','1987 current photographed Maxx sign independent alpha layer'))]
  assert len(mats)==7
  tex=[]
  for m in mats:
   node=next(n for n in m.node_tree.nodes if n.type=='TEX_IMAGE');im=node.image;assert im.packed_file;tex.append({'material':m.name,'size':list(im.size),'packed':True})
  out[mode]['textures']=tex
assert out['day']['meshHashes']==out['dusk']['meshHashes']==out['night']['meshHashes']
(R/'hotel-three-mode-native-reopen-public.json').write_text(json.dumps({'limits':'Seven exact shared day/dusk/night physical and source appearance geometry meshes. Historical day/night photos not independent contemporary validations. Current branding is separate private source layer.','modes':out},indent=2));print('VERIFIED seven exact shared hotel meshes in all three modes, seven packed day and night images each',flush=True)
