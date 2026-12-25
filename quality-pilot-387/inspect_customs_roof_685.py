"""Inspect existing roof mesh components below measured cap height; avoid
removing upper tower or genuine modeled entrance elements."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';k=json.load(open(p/'customs-front-661/main-facade-663-report-private.json'));C=np.array(k['planeCenterXZ']);a=np.deg2rad(k['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);rows=[]
for i in [3,13]:
 o=bpy.data.objects[f'landmark 178407318 part {i}'];V=np.array([o.matrix_world@v.co for v in o.data.vertices]);A=V[:,:2].copy();A[:,1]*=-1;X=np.stack([(A-C)@E,(A-C)@N,V[:,2]],-1)
 for f in o.data.polygons:
  Q=X[np.array(f.vertices)];y0=Q[:,2].min();y1=Q[:,2].max()
  if y0<45:rows.append({'part':i,'face':f.index,'min':np.round(Q.min(0),3).tolist(),'max':np.round(Q.max(0),3).tolist(),'center':np.round(Q.mean(0),3).tolist(),'verts':len(f.vertices)})
(p/'customs-front-661/roof-existing-685-private.json').write_text(json.dumps(rows,indent=2));print(rows)
