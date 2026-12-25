"""Candidate higher-detail four HSRD walking scan templates. Existing scene
positions and rotations unchanged; linked instance reuse preserves memory."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';D=json.load(open(p/'hsrd-508-lod1-template-report.json'));wanted=[q['collection'] for q in D['templates']]
with bpy.data.libraries.load(str(p/'hsrd-508-lod1-templates-private.blend'),link=False) as (a,b):
 assert all(n in a.collections for n in wanted);b.collections=wanted
new={q['id']:bpy.data.collections[q['collection']] for q in D['templates']};counts={q['id']:0 for q in D['templates']};near=[]
for o in bpy.data.objects:
 if not o.name.startswith('crowd CC0') or not o.instance_collection:continue
 old=o.instance_collection.name
 id=next((k for k in new if old.endswith(k)),None)
 if id:o.instance_collection=new[id];counts[id]+=1
 near.append({'instance':o.name,'scan':id or old,'location':[float(v) for v in o.location]})
rep={'updatedInstances':sum(counts.values()),'counts':counts,'nativeScans':len(new),'source':D['credit'],'limits':'Static anonymous poses; new detail does not supply animation, exact skin illumination or location-specific persons.'}
(p/'hsrd-508-lod1-scene-report.json').write_text(json.dumps(rep,indent=2));(p/'hsrd-508-lod1-instance-positions-private.json').write_text(json.dumps(near,indent=2));print(rep,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-508-lod1-candidate.blend'))
