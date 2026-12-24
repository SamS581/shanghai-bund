"""Reintegrate prior verified Overture footprints and the independent height
resolution into the physically modeled quality scene. Preserve individually
modeled landmarks. Existing location source and height provenance retained."""
import bpy,json,gzip,numpy as np,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';D=json.load(open(p/'context-406.json'));landmarks={x['id'] for x in json.load(gzip.open(p/'landmarks.json.gz'))['landmarks']}
# Existing PBR procedural context materials.
historic=bpy.data.materials['context masonry with modeled window relief'];modern=bpy.data.materials['context glass curtainwall']
updated=[];added=[];skipped=[]
for b in D['buildings']:
 if not b['context']:
  if b['id'] in landmarks or b['id'] in {'10691100','165792123','376075961','40778038'}:continue
  key=('solid east context ' if b['bank']=='east' else 'solid building ')+b['id'];o=bpy.data.objects.get(key)
  if not o or o.type!='MESH':continue
  old=b['originalHeight'];new=b['height']
  if abs(new-old)<.3 or old<1:continue
  a=o.data;v=np.empty(len(a.vertices)*3,'f4');a.vertices.foreach_get('co',v);v=v.reshape(-1,3);lo=v[:,2].min();h=v[:,2].max()-lo
  if h<1:continue
  v[:,2]=lo+(v[:,2]-lo)*new/h;a.vertices.foreach_set('co',v.ravel());a.update()
  if a.materials:a.materials[0]=modern if new>35 else historic
  updated.append({'id':b['id'],'bank':b['bank'],'oldHeight':old,'newHeight':new,'source':b['source']});continue
 ring=b['ring'];z=np.mean([q[1] for q in ring]);x=np.mean([q[0] for q in ring]);h=float(b['height']);N=len(ring)
 if N<3 or h<1:continue
 key=('solid east context ' if b['bank']=='east' else 'solid building ')+b['id']
 if bpy.data.objects.get(key):continue
 bottom=-3.4;top=bottom+h;P=[];F=[];UV=[]
 for i,(x,z) in enumerate(ring):
  q,r=ring[(i+1)%N];L=math.hypot(q-x,r-z);k=len(P);P.extend([(x,-z,bottom),(q,-r,bottom),(q,-r,top),(x,-z,top)]);F.append((k,k+1,k+2,k+3));UV.extend([(0,0),(L/3.1,0),(L/3.1,h/3.4),(0,h/3.4)])
 k=len(P);P.extend([(x,-z,top) for x,z in ring]);UV.extend([(x/3.1,z/3.1) for x,z in ring]);F.append(tuple(range(k,k+N)))
 me=bpy.data.meshes.new(key);me.from_pydata(P,[],F);me.update();o=bpy.data.objects.new(key,me);bpy.context.collection.objects.link(o);me.materials.append(modern if h>35 else historic);u=me.uv_layers.new(name='UVMap');idx=np.empty(len(me.loops),'i4');me.loops.foreach_get('vertex_index',idx);u.data.foreach_set('uv',np.asarray(UV,'f4')[idx].ravel());o.hide_render=False;added.append({'id':b['id'],'bank':b['bank'],'height':h,'heightSource':b['source']})
rep={'addedFootprints':len(added),'addedByBank':{k:sum(q['bank']==k for q in added) for k in ['east','west']},'heightChanges':len(updated),'heightSourceCounts':{k:sum(q['source']==k for q in updated) for k in sorted(set(q['source'] for q in updated))},'publishedTowerHeights':[q for q in updated if q['source'].startswith('CVU')],'heightCorrections':updated,'sources':D['sources'],'limits':D['limits']}
(p/'context406-report.json').write_text(json.dumps(rep,indent=2));print({k:v for k,v in rep.items() if k!='heightCorrections'},flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-406-context.blend'))
