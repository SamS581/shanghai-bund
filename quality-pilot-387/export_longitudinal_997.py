"""Export actual existing mapped context mesh geometry for 979 candidate
objects. No scene edits, not a new reconstruction. Compare candidate depth
points to actual scene roof/planes rather than relying on name lookup."""
import bpy,json,numpy as np,re
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'longitudinal-map-979';r=json.load(open(d/'association-979-public.json'))
wanted=[q for q in r['rows'] if q['strictMappedAssociation']]
rows=[];objs=[]
for q in wanted:
 id=str(q['id']);found=[o for o in bpy.data.objects if o.type=='MESH' and re.search(r'\b'+id+r'\b',o.name)]
 for o in found:
  v=np.array([o.matrix_world@x.co for x in o.data.vertices]);P=np.stack([v[:,0],v[:,2],-v[:,1]],axis=-1)
  faces=[list(f.vertices) for f in o.data.polygons]
  row={'id':q['id'],'object':o.name,'hideRender':bool(o.hide_render),'actualMinM':P.min(0).tolist(),'actualMaxM':P.max(0).tolist(),'faceCount':len(faces),'sampleHeightP90M':q['sampleHeight10_50_90M'][2],'p90AboveModelTopM':float(q['sampleHeight10_50_90M'][2]-P[:,1].max()),'sourceIndependentAnchors':q['anchorCount'],'sourcePointCount':q['pointsWithin12m'],'materialNames':[ma.name for ma in o.data.materials if ma]}
  rows.append(row);objs.append({**row,'V':P.tolist(),'F':faces})
(d/'actual-context-997-private.json').write_text(json.dumps(objs,indent=2));(d/'actual-context-997-public.json').write_text(json.dumps({'objects':rows,'strictMapCandidates':len(wanted),'objectsLocated':len(rows),'limits':'Actual exported geometry, stereo points assigned using approximate footprint proximity. Above-model height mismatch is only a candidate diagnostic; source silhouettes required before height changes.'},indent=2));print('997',[(q['object'],round(q['actualMaxM'][1],1),round(q['p90AboveModelTopM'],1)) for q in rows],flush=True)
