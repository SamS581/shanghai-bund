"""Swap only class-separated photo atlas images on 781/783 shader nodes,
preserving geometry and physical fallback. Day uses modest radiance;
night retains real facade illumination without duplicate window edges."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';rows=[]
for name in ['714 front limestone','714 front limestone pilaster','714 front dark glazing','714 tall lobby glazing']:
 ma=bpy.data.materials.get(name)
 if not ma:continue
 n=ma.node_tree.nodes;kind='glass' if 'glazing' in name else 'stone'
 for mode,key,root in [('day','781 original daylight rectified','daylight-west-781'),('night','783 original nighttime rectified','night-west-783')]:
  q=n.get(key)
  if not q:continue
  q.image=bpy.data.images.load(str(p/root/f'{mode}-{kind}-787-rgba.png'),check_existing=True);q.image.pack();rows.append({'material':name,'mode':mode,'class':kind})
print('787',rows,flush=True)
