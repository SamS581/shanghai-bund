"""Reversible source-disconfirmed generic fixture cleanup and physically reflective rail.
No true source-measured lantern or pier removed. No invented lamp placement; the
source underrail bright spots failed the common-station group gate, so only a
non-emissive steel material candidate is prepared for actual comparison.
"""
import bpy,json,numpy as np
from mathutils import Vector
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(fixtures=True,rails=True):
 D=json.loads((R/'original-corridor-middle-legacy-fixture-removal-selection-private.json').read_text());L=json.loads((R/'original-corridor-middle-underrail-light-fit-private.json').read_text());hidden=[];changed=[]
 if fixtures:
  for q in D:
   assert len(q['clearTrainingViews'])>=2 and len(q['exactObjects'])==2
   for e in q['exactObjects']:
    o=bpy.data.objects[e['name']];assert o.type=='MESH' and len(o.data.vertices)==e['vertices'] and o.name.startswith('2004 inferred distant promenade lamp ');v=np.array([o.matrix_world@Vector(x)for x in o.bound_box]);assert np.linalg.norm((v.min(0)+v.max(0))/2-np.asarray(e['center']))<.001 and np.max(abs((v.max(0)-v.min(0))-np.asarray(e['extent'])))<.001;o.hide_render=True;hidden.append(o.name)
 if rails:
  for reg in ('third','fourth'):
   for kind,color,metal,rough in [('horizontal tension lines',(.42,.45,.46,1),.88,.24),('top and lower rails',(.045,.049,.05,1),.58,.24)]:
    o=bpy.data.objects[f'2004 {reg} corridor bowed railing {kind}'];assert o.type=='MESH' and len(o.data.materials)==1;old=o.data.materials[0];mat=old.copy();mat.name=f'2004 {reg} source-observed reflective {kind} candidate';P=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED');P.inputs['Base Color'].default_value=color;P.inputs['Metallic'].default_value=metal;P.inputs['Roughness'].default_value=rough
    assert P.inputs['Emission Strength'].default_value==0.;o.data=o.data.copy();o.data.materials[0]=mat;changed.append(dict(object=o.name,prior=old.name,material=mat.name,roughness=rough,metallic=metal))
 bpy.context.view_layer.update();return dict(hiddenGenericFixtureObjects=len(hidden),sourceDisconfirmingViews=sum(len(q['clearTrainingViews'])for q in D) if fixtures else 0,changedRailMeshes=changed,sourceAppearance=L['aggregate'],newLights=0,limits='Local third/fourth region candidate. Exact source-disconfirmed duplicated generic fixtures hidden reversibly; true tracked pier masts, shades, lights, and rail geometry untouched. Physically reflective non-emissive material, no invented fixture positions or photometric claim.')
