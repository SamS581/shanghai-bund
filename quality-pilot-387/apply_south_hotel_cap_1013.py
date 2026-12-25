"""Reversible cap of oversized south hotel shell; no other city mesh changed."""
import bpy,json
from pathlib import Path
p=Path('quality-pilot-387/south-finance-981')
r=json.load(open(p/'hotel-cap-1011-public.json'));v=json.load(open(p/'hotel-cap-1012-public.json'));assert v['stagedForActualRender']
o=bpy.data.objects[r['object']];M=o.matrix_world.copy();inv=M.inverted();o.data=o.data.copy()
z=[(M@v.co).z for v in o.data.vertices];base=min(z);old=r['oldTopM'];new=r['capM'];assert abs(max(z)-old)<.05
for v in o.data.vertices:
 q=M@v.co;q.z=base+(q.z-base)*(new-base)/(old-base);v.co=inv@q
o.data.update();print('1013 south hotel cap',old,new,flush=True)
