"""Correct supported oversized inferred crowns 04/05 using a bounded
existing-root scale trial. Preserve root ground position and branch/leaf
alignment. Apply source-supported seasonal warm pigments to nearby trees
03/04 only; no whole-scene vegetation change."""
import bpy,numpy as np,json,sys
from pathlib import Path
from mathutils import Matrix,Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];Q=np.load(R/'northern-tree-samples-private.npz');G=np.load(R/'northern-lawn-landward-support-private.npz');height=float(G['height']);world=lambda p:Vector((p[0],-p[2],p[1]));fit=json.loads((R/'northern-tree-scale-fit-public.json').read_text())['trees'];rep={}
# Avoid best unbounded vertical scale .4, which would bury foliage below the
# raised lawn. Retain physically plausible visible crown heights and aspect.
for j,sx,sy in [(4,.65,.60),(5,.55,.60)]:
 base=f'1947 inferred northern tree {j:02d}';root=Q[f'root{j:02d}'];p=Q[f'tree{j:02d}'];top=float(root[1]+sy*(p[:,1].max()-root[1])-height);assert 1.3<top<3.2
 rw=world(root);X=Matrix.Translation(rw)@Matrix.Diagonal((sx,sx,sy,1.))@Matrix.Translation(-rw)
 for kind in ('leaves','branches'):
  o=bpy.data.objects[base+' '+kind];o.matrix_world=X@o.matrix_world
 prior=fit[str(j)]['baseline']['medianNeutral'];trial=next(v for v in fit[str(j)]['allTrials']if v['sx']==sx and v['sy']==sy)
 rep[str(j)]={'horizontalScale':sx,'verticalScale':sy,'crownTopAboveExistingLawnM':top,'sourceTrainingNeutralFractionPrior':prior,'sourceTrainingNeutralFractionCandidate':trial['medianNeutral'],'rootUnchanged':True}
# The independent along-source warm-color ray audit supports two crowns.
palette=[(.13,.10,.022),(.22,.16,.025),(.25,.14,.016),(.32,.19,.025),(.19,.13,.02),(.22,.19,.035),(.17,.13,.021)]
for j in (3,4):
 o=bpy.data.objects[f'1947 inferred northern tree {j:02d} leaves'];o.data=o.data.copy();count=0
 for k,m in enumerate(list(o.data.materials)):
  if k>=len(palette) or not m or not m.use_nodes:continue
  n=next((x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED'),None)
  if not n or n.inputs['Base Color'].is_linked:continue
  c=m.copy();c.name=f'2002 source-supported autumn pigment tree{j:02d} {k:02d}';z=next(x for x in c.node_tree.nodes if x.type=='BSDF_PRINCIPLED');z.inputs['Base Color'].default_value=(*palette[k],1);o.data.materials[k]=c;count+=1
 rep.setdefault(str(j),{})['warmMaterialSlots']=count;rep[str(j)]['totalMaterialSlots']=len(o.data.materials)
(R/f'northern-landward-tree-refine-{mode}-public.json').write_text(json.dumps({'limits':'Training-only inferred crown scale around retained existing root, actual rendered validation required; bounded warm albedo palette based on source warm-color rays, not measured material reflectance.','trees':rep},indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-landward-tree-refine-2002-trial.blend'),compress=False)
