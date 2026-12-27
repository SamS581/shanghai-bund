import bpy,json,numpy as np
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-deck-native-ground-1808';O.mkdir(exist_ok=True);s=bpy.context.scene;ob=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];bpy.context.view_layer.update()
v=np.array([tuple(ob.matrix_world@q.co) for q in ob.data.vertices])[:,[0,2,1]];v[:,2]*=-1
print('verts',len(v),'polygons',len(ob.data.polygons),'bounds',v.min(0),v.max(0))
assert len(v)==3075 and len(ob.data.polygons)==2928
V=v.reshape(123,25,3);xyz=V[:,0];width=np.linalg.norm(V[:,-1,[0,2]]-V[:,0,[0,2]],axis=1);normal=(V[:,-1,[0,2]]-V[:,0,[0,2]])/width[:,None]
np.savez_compressed(O/'selected-deck-grid-private.npz',V=V,width=width,normal=normal)
print('first',V[0,::6]);print('middle',V[61,::6]);print('last',V[-1,::6])
print('materials',[(m.name, [n.type for n in m.node_tree.nodes] if m.use_nodes else []) for m in ob.data.materials])
