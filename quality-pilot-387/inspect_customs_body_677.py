"""Inspect current authored Customs generic volume and façade topology.
Read-only geometry diagnostic, no scene save."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';m=json.load(open(p/'customs-front-661/main-facade-663-report-private.json'));C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);out=[]
for name in ['solid building 178407318']+[f'landmark 178407318 part {j}' for j in range(14)]:
 o=bpy.data.objects.get(name)
 if not o:continue
 V=np.array([o.matrix_world@q.co for q in o.data.vertices]);A=V[:,[0,1]].copy();A[:,1]*=-1;X=np.stack([(A-C)@E,(A-C)@N,V[:,2]],axis=-1)
 rows=[];faces=o.data.polygons
 for f in faces:
  Q=X[np.array(f.vertices)];a0=Q.min(0);b0=Q.max(0)
  if name=='solid building 178407318' or len(faces)<10:rows.append({'index':f.index,'nVerts':len(f.vertices),'min':a0.tolist(),'max':b0.tolist(),'normal':list(f.normal),'materialIndex':f.material_index})
 out.append({'name':name,'hidden':o.hide_render,'numVerts':len(V),'faces':len(faces),'min':X.min(0).tolist(),'max':X.max(0).tolist(),'materials':[q.name if q else None for q in o.data.materials],'faceDetails':rows})
(p/'customs-side-672/existing-body-677-private.json').write_text(json.dumps(out,indent=2));print([(r['name'],r['hidden'],r['numVerts'],r['faces'],np.round(r['min'],2),np.round(r['max'],2)) for r in out],flush=True)
