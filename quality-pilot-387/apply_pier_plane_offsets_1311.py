"""Candidate near-field pier geometry correction after train depth split.
Shift only front vertices along the validated parallel face normal, preserve
topology/shared side walls/cap/UV. Snapshot prior state and gate explicitly.
No collision change, no final selection; test each whole-photo reserve."""
import bpy,json,os,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';D=json.load(open(p/'pier-plane-audit-1309/offsets-1309-private.json'));faces=json.load(open(p/'pier-surface-faces-543-private.json'));rows=[]
for q in D['rows']:
 if not q['accepted']:continue
 a=faces[q['index']];ob=bpy.data.objects.get(a['object']);assert ob and ob.type=='MESH';ob.data=ob.data.copy();poly=ob.data.polygons[a['face']];vix=list(poly.vertices);assert len(vix)==4
 origin=np.array([list(ob.matrix_world@ob.data.vertices[j].co) for j in vix]);source=np.array(a['world']);sourceB=source[:,[0,2,1]].copy();sourceB[:,1]*=-1
 # Match original vertex coordinates independently, not just object name.
 assert max(np.min(np.linalg.norm(origin[:,None,:]-sourceB[None,:,:],axis=-1),axis=1))<.025,(a['object'],origin,sourceB)
 N=np.array(q['normalWorld']);delta=Vector((N[0],-N[2],N[1]))*q['offsetM'];ld=ob.matrix_world.inverted().to_3x3()@delta;orig=[ob.data.vertices[j].co.copy() for j in vix];rows.append((ob,vix,orig,ld,q))
assert len(rows)==3
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);gate=os.getenv('BUND_PIER_PLANES','0')=='1'
 for ob,ids,orig,delta,q in rows:
  for i,v in zip(ids,orig):ob.data.vertices[i].co=v+delta if gate else v
  ob.data.update()
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'pier-plane-audit-1309/scene-1311-public.json').write_text(json.dumps({'objects':[{'name':ob.name,'faceIndex':q['index'],'offsetM':q['offsetM'],'beforeReserveAbsM':q['beforeReserveAbsM'],'afterReserveAbsM':q['afterReserveAbsM']} for ob,ids,orig,delta,q in rows],'limits':'Three fixed front-face offset candidates (one previously triangulated); exact prior local mesh checked before alteration, connected side faces preserved. Geometry tests only; source appearance holdouts excluded.'},indent=2));print('1311 adjusted candidate pier front surfaces',len(rows),flush=True)
