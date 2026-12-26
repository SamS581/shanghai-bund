"""Export current compact physical east skyline geometry exactly once.
Newly computed modeled depth is required; older depth/identity maps
belong to older differing scene geometry and must not be reused.
"""
import bpy,numpy as np,json
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-native-night-1695'
cf=bpy.data.collections['1667 mapped far bank scenic geometry'];obs=[o for o in cf.objects if o.type=='MESH' and not o.hide_render and o.name not in ('mapped far east land actual bank','actual far east retaining shoreline','actual far east bank walk strip')];obs.append(bpy.data.objects['1651 mapped city proxy context']);tris=[];labels=[];names=[]
for k,o in enumerate(obs):
 me=o.data;me.calc_loop_triangles();v=np.array([tuple(o.matrix_world@q.co)for q in me.vertices],dtype=np.float32);faces=np.array([tuple(t.vertices)for t in me.loop_triangles],dtype=np.int32);a=v[faces]
 good=np.ones(len(a),bool)
 if o.name=='1651 mapped city proxy context':good&=a.mean(1)[:,0]>400
 # exclude geometry outside reasonable far skyline domain.
 good&=a.mean(1)[:,0]>400
 a=a[good];tris.append(a);labels.append(np.full(len(a),k,np.int32));names.append({'object':o.name,'surfaceTriangles':len(a),'id':k})
T=np.concatenate(tris);L=np.concatenate(labels)
np.savez_compressed(O/'current-skyline-night-triangles-private.npz',T=T,L=L)
r={'objects':len(obs),'triangles':len(T),'objectNames':names,'limit':'Current exact model geometry (not surveyed). East skyline scenery only; no water, terrain, ferry or new Pudong route development.'};(O/'night-geometry-export-public.json').write_text(json.dumps(r,indent=2));print('export',len(T))
