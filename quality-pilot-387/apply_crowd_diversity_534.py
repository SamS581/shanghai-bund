"""Apply the validated no-duplicate-neighbor assignment, retaining scan
counts, exact anonymous positions and rotations."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';changes=json.load(open(p/'crowd-diversity-534-map-private.json'));objects=[o for o in bpy.data.objects if o.name.startswith('crowd CC0') and o.instance_collection];templates={o.instance_collection.name.split()[-1]:o.instance_collection for o in objects};assert len(templates)==10
for q in changes:
 o=bpy.data.objects[q['instance']];assert o.instance_collection.name.split()[-1]==q['oldScan'];o.instance_collection=templates[q['newScan']]
print('applied diversified template assignment',len(changes),flush=True)
