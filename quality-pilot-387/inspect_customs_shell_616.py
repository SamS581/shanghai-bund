"""Inspect actual Blender mesh height and radial bounds before replacing only
the clock shaft/housing, preserving roofs and lantern above."""
import bpy,numpy as np,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';C=np.array([-59.08,-114.66]);rep=[]
for j in [3,13,14,15,16,17,18,19,20]:
 o=bpy.data.objects.get(f'landmark 178407318 part {j}');M=o.matrix_world;V=np.array([M@v.co for v in o.data.vertices]);r=np.linalg.norm(V[:,:2]-C,axis=1)
 bands=[]
 for lo,hi in [(0,39.5),(39.5,42),(42,49),(49,58.6),(58.6,90)]:
  A=(V[:,2]>=lo)&(V[:,2]<hi)
  if A.any():
   bands.append({'heightBandM':[lo,hi],'vertices':int(A.sum()),'xyRadiusRangeM':[float(r[A].min()),float(r[A].max())],'zRangeM':[float(V[A,2].min()),float(V[A,2].max())]})
 rep.append({'part':j,'hidden':o.hide_render,'vertexCount':len(V),'polygonCount':len(o.data.polygons),'bands':bands})
(p/'customs-tower-native-614/old-shell-inspection-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
