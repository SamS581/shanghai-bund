"""Re-use the existing measured lantern geometry at source/map estimated
distant scenic positions, not independently surveyed fixtures. A 2025 source
view plus public OSM shoreline and actual current ground rays support the
location hypotheses; 2026 direct triangulation did not pass. No point lights,
no new walkable space, no interpolated unobserved positions."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Matrix,Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';P=R/'heritage-night-public-references'
def build():
 D=json.load(open(P/'distant-lamp-ground-audit-private.json'));s=bpy.context.scene
 names=['1712 measured A dark lantern frame','1712 measured A opal shade'];templates=[bpy.data.objects[n]for n in names]
 V=np.concatenate([np.array([tuple(o.matrix_world@Vector(v))for v in o.bound_box])for o in templates]);lo,hi=V.min(0),V.max(0);center=(lo+hi)/2;base=np.r_[center[:2],lo[2]];nominal=hi[2]-lo[2]
 result=[]
 for i,q in enumerate(D['accepted']):
  g=np.asarray(q['ground']);p=np.asarray(q['worldTop']);height=float(np.clip(q['heightM'],3.,3.8));factor=height/nominal
  transform=Matrix.Translation(Vector(g))@Matrix.Diagonal((1,1,factor,1))@Matrix.Translation(-Vector(base))
  for j,t in enumerate(templates):
   name=f'2004 inferred distant promenade lamp {i:02} {j}';assert name not in bpy.data.objects;new=t.copy();new.data=t.data;new.name=name;new.parent=None;s.collection.objects.link(new);new.matrix_world=transform@t.matrix_world;new.hide_render=False;new.hide_viewport=False
  result.append(dict(index=i,heightM=height,ground=g.tolist(),sourceHeightM=float(q['heightM']),top=(g+np.array([0,0,height])).tolist()))
 assert len(result)==len(D['accepted'])
 return dict(estimatedFixtures=len(result),sharedTemplateMeshes=len(templates),nominalTemplateHeightM=float(nominal),noAddedPointLights=True,limits='Single-source plus public mapped bank, ground-checked inferred positions; no successful contemporary two-ray triangulation. Heights bounded to plausible measured-template scale.',placements=result)
