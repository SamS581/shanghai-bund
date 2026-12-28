"""Alternative to replacing whole inferred hedge row. Retain the existing
visually supported dense geometry, shift it within source-tested 0.75m,
keep only separate end shrubs from new triangulated tracks, and retain
physically grounded new planting bed. Actual ground probes before selection."""
import bpy,numpy as np,json,sys
from pathlib import Path
from mathutils import Matrix,Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';G=np.load(R/'northern-lawn-landward-support-private.npz');N=G['N'];h=float(G['height']);P=np.load(R/'northern-existing-hedge-samples-private.npz')['points'];T=json.loads((R/'northern-landward-shrub-build-dusk-public.json').read_text());s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();shift=-.75;Q=P.copy();Q[:,[0,2]]+=shift*N;low=Q[Q[:,1]<h+.20];rng=np.random.default_rng(2003);low=low[rng.choice(len(low),min(180,len(low)),replace=False)];support=0
for x,y,z in low:
 loc=Vector((x,-z,h+.7))
 for j in range(25):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=6)
  if not hit:break
  if o.type=='MESH' and n.z>.65 and abs(l.z-h)<.18 and any(k in o.name.lower()for k in ('planting bed','grass surface','lawn extension','turf infill','terrace continuation')):
   support+=1;break
  loc=l+Vector((0,0,-.025))
# Ground probes for outer leaves need not be exact root probes, but reject
# ungrounded wholesale movement if fewer than 65% have terrace underneath.
assert support/len(low)>=.65,(support,len(low))
old=bpy.data.objects['1718 detailed source-fit six shrub crowns'];old.hide_render=False;old.matrix_world=Matrix.Translation(Vector((shift*N[0],-shift*N[1],0)))@old.matrix_world
kept=[]
for v in T['created']:
 i=v['sourceTrack'];show=i in (0,2)
 for suffix in ('leaves','inner foliage'):
  o=bpy.data.objects[f'2003 source-triangulated shrub {i:02d} {suffix}'];o.hide_render=not show
 if show:kept.append(i)
# Real planting bed appears grass in the photographs; expose green physical
# albedo where no leaf covers the inferred soil bed.
bed=bpy.data.objects['2003 source supported shrub planting bed'];bed.data.materials[0]=bpy.data.materials['2003 source-informed vivid green turf physical albedo']
mode=sys.argv[-1];rep={'limits':'Bounded training-only existing hedge shift, actual physical ground support probes, retain source fitted separate endpoint shrubs only. Inferred bed shape, no surveyed roots.','crossShiftM':shift,'groundFootprintProbes':len(low),'supportedProbes':support,'keptNewEndpointTrackCount':len(kept),'keptDenseExistingHedge':True}
(R/f'northern-landward-hedge-hybrid-{mode}-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-landward-hedge-hybrid-2003-trial.blend'),compress=False)
