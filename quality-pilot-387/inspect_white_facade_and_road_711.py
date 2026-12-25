"""Locate actual existing mapped building behind the fitted white facade,
and inventory roadway/vehicle geometry for a later context realism pass."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'white-facade-front-707';m=json.load(open(d/'window-axes-708-private.json'));C=np.array(m['centerXZ']);a=np.deg2rad(m['orientationEastDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);rows=[];road=[]
for o in bpy.data.objects:
 if o.type!='MESH':continue
 if not o.name.startswith(('landmark ','solid building ','solid west context','solid east context')):
  if any(k in o.name.lower() for k in ['road','street','traffic','car ','bus','vehicle','tire','crosswalk','asphalt','lane']):
   V=np.array([o.matrix_world@__import__('mathutils').Vector(v) for v in o.bound_box]);road.append({'name':o.name,'min':V.min(0).tolist(),'max':V.max(0).tolist(),'hidden':o.hide_render})
  continue
 V=np.array([o.matrix_world@v.co for v in o.data.vertices]);
 if not len(V):continue
 X=V[:,[0,1]].copy();X[:,1]*=-1;X-=C;en=np.stack([X@E,X@N,V[:,2]],-1);lo=en.min(0);hi=en.max(0)
 if hi[0]>-20 and lo[0]<7 and hi[1]>-15 and lo[1]<18 and hi[2]>8:
  rows.append({'name':o.name,'localMin':lo.tolist(),'localMax':hi.tolist(),'hidden':o.hide_render,'vertices':len(V),'materials':[{'name':q.name,'images':[n.image.name for n in q.node_tree.nodes if n.type=='TEX_IMAGE' and n.image]} for q in o.data.materials if q and q.use_nodes]})
(d/'existing-scene-711-private.json').write_text(json.dumps({'buildingCandidates':rows,'streetGeometry':road},indent=2));print('711 buildings',rows,'road count',len(road),flush=True)
