"""Add only actual multi-source silhouette-supported inferred building
masses to shared geometry. Stable opaque surfaces, no floating splat/
measured-surface fragments. Native source projection and depth gating follow."""
import bpy,json,numpy as np,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';D=json.load(open(p/'gap-volumes-425/report.json'))['accepted'];ma=bpy.data.materials['context glass curtainwall'];reported=[]
for a in D:
 ring=a['ring'];h=float(a['heightM']);bottom=-3.4;P=[];F=[];UV=[];key='solid east context inferred-gap-'+str(a['id'])
 for i,(x,z) in enumerate(ring):
  q,r=ring[(i+1)%len(ring)];L=math.hypot(q-x,r-z);k=len(P);P.extend([(x,-z,bottom),(q,-r,bottom),(q,-r,h),(x,-z,h)]);F.append((k,k+1,k+2,k+3));UV.extend([(0,0),(L/3.1,0),(L/3.1,(h-bottom)/3.4),(0,(h-bottom)/3.4)])
 k=len(P);P.extend([(x,-z,h) for x,z in ring]);UV.extend([(x/3.1,z/3.1) for x,z in ring]);F.append(tuple(range(k,k+len(ring))))
 me=bpy.data.meshes.new(key);me.from_pydata(P,[],F);me.update();o=bpy.data.objects.new(key,me);bpy.context.collection.objects.link(o);me.materials.append(ma);uv=me.uv_layers.new(name='UVMap');ids=np.empty(len(me.loops),'i4');me.loops.foreach_get('vertex_index',ids);uv.data.foreach_set('uv',np.asarray(UV,'f4')[ids].ravel());o.hide_render=False;reported.append({'name':key,'heightM':h,'medianActualSourceSilhouette':a['medianMaskFraction'],'min':a['minimumMaskFraction'],'inferred':True})
(p/'gap-volumes-425/scene-volume-report.json').write_text(json.dumps({'added':reported,'limits':'Inferred solid volumes only where frozen actual training silhouettes and independent stereo support candidate height/range. Native source depth projection tested separately.'},indent=2));print(reported,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-426-volume-candidate.blend'))
