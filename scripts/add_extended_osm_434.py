"""Extend actual solid city with official OSM map footprints and separate
CNBH raster/observed stereo heights. Replace inferred volumes when a
corresponding measured mapped footprint is available. No new source imagery."""
import bpy,json,numpy as np,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';D=json.load(open(p/'osm-extent-432/buildings-433.json'));historic=bpy.data.materials['context masonry with modeled window relief'];modern=bpy.data.materials['context glass curtainwall']
removed=[]
for i in [9,11]:
 o=bpy.data.objects.get('solid east context inferred-gap-'+str(i))
 if o:bpy.data.objects.remove(o,do_unlink=True);removed.append(i)
added=[]
for b in D['buildings']:
 ring=b['ring'];h=float(b['height']);N=len(ring)
 if N<3 or h<1:continue
 key='solid east context '+b['id']
 if bpy.data.objects.get(key):continue
 bottom=-3.4;top=bottom+h;P=[];F=[];UV=[]
 for i,(x,z) in enumerate(ring):
  q,r=ring[(i+1)%N];L=math.hypot(q-x,r-z);k=len(P);P.extend([(x,-z,bottom),(q,-r,bottom),(q,-r,top),(x,-z,top)]);F.append((k,k+1,k+2,k+3));UV.extend([(0,0),(L/3.1,0),(L/3.1,h/3.4),(0,h/3.4)])
 k=len(P);P.extend([(x,-z,top) for x,z in ring]);UV.extend([(x/3.1,z/3.1) for x,z in ring]);F.append(tuple(range(k,k+N)))
 me=bpy.data.meshes.new(key);me.from_pydata(P,[],F);me.update();o=bpy.data.objects.new(key,me);bpy.context.collection.objects.link(o);me.materials.append(modern if h>35 else historic);uv=me.uv_layers.new(name='UVMap');idx=np.empty(len(me.loops),'i4');me.loops.foreach_get('vertex_index',idx);uv.data.foreach_set('uv',np.asarray(UV,'f4')[idx].ravel());added.append({'id':b['id'],'heightSource':b['heightSource'],'heightM':h})
report={'newMappedFootprints':len(added),'heightSourceCounts':D['report']['heightSourceCounts'],'removedInferredVolumeIds':removed,'limits':'Actual OSM geometry with height estimates as separately attributed. Earlier unverified alternate volume replaced by mapped footprint. All hidden sides still approximate; source projection validation follows.'};(p/'osm-extent-432/scene-434-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-434-map-candidate.blend'))
