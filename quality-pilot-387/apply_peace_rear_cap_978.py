"""Independent-silhouette-qualified generic rear volume candidate.
Historic Peace Hotel landmark roof and facade untouched."""
import bpy,json
from pathlib import Path
p=Path('quality-pilot-387/peace-rear-cap-977');r=json.load(open(p/'evaluation-977-public.json'))
assert r['stagedForActualRender']
o=bpy.data.objects[r['object']];M=o.matrix_world.copy();inv=M.inverted();o.data=o.data.copy()
base=r['baseM'];old=r['originalTopM'];new=r['candidateTopM'];z=[(M@v.co).z for v in o.data.vertices];assert abs(max(z)-old)<.05 and abs(min(z)-base)<.05
for v in o.data.vertices:
 q=M@v.co;q.z=base+(q.z-base)*(new-base)/(old-base);v.co=inv@q
o.data.update();print('978 generic rear cap',old,new,flush=True)
