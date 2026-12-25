"""Replace only selected existing measured-envelope central canopy analogues
with alternative dense botanical models. Same established trunk locations
and fitted radius/height; no new unobserved tree centers. Two CC0 variants
are generic visual analogues, not assertions of local species.
"""
import bpy,numpy as np,json,math
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'street-trees-735';D=json.load(open(p/'missing-canopies-479-scene-report.json'));T=json.load(open(d/'tree-templates-735-public.json'));A=np.load(p/'central-canopy-703/dense-canopy-candidates-private.npz');P=A['positions'];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
with bpy.data.libraries.load(str(d/'tree-templates-735.blend'),link=False) as (avail,tgt):tgt.collections=[x for x in avail.collections if x.startswith('735 tree ')]
cols={x.name:x for x in tgt.collections if x};assert len(cols)==6
rows=[];skips=[]
for i,q in enumerate(D['newTrees']):
 x,y,z=q['centerM']
 if not 20<z<145:continue
 r=float(q['radiusM']);h=float(q['heightM'])
 # Require this tree's actual training voxel evidence at its retained center.
 n=int(((np.linalg.norm(P[:,[0,2]]-[x,z],axis=1)<r+1.3)&(P[:,1]>y+2)).sum())
 if n<80:skips.append({'index':i,'reason':'insufficient later central support'});continue
 # Existing names derive from the accepted 479 source order.
 old=bpy.data.objects.get(f'cross-supported new canopy analogue 479-{i:02d}')
 if not old:skips.append({'index':i,'reason':'old accepted tree missing'});continue
 # Match measured envelope, do not expand into walkable strip.
 if x+r>np.interp(z,E[:,0],E[:,1])-4.2:
  skips.append({'index':i,'reason':'would approach walking envelope'});continue
 kind='european-beech' if h/(2*r)>1.5 else 'plane-tree';v=i%3;c=cols[f'735 tree {kind} {v}'];b=T[kind]['worldBoundsM']
 # Use original accepted height and radius exactly, alternate leaf/trunk
 # topology only. Avoid replacing any selected tree outside central block.
 old.hide_render=True;old.hide_viewport=True
 o=bpy.data.objects.new(f'736 measured-envelope alternative tree {i:02d}',None);o.instance_type='COLLECTION';o.instance_collection=c;bpy.context.collection.objects.link(o);o.location=(x,-z,y);o.rotation_euler.z=math.radians((i*137.5+41)%360);o.scale=(2*r/b[0],2*r/b[1],h/b[2])
 rows.append({'priorTreeIndex':i,'template':kind,'radiusM':r,'heightM':h,'laterSupportingCenters':n,'minimumHorizontalWalkCenterGapM':float(np.interp(z,E[:,0],E[:,1])-(x+r))})
rep={'replacedExistingTreeEnvelopes':len(rows),'rows':rows,'skipped':skips,'limits':'Actual previously supported trunk center and bounding envelope retained; alternative botanical geometry/texture and seasonal hue are generic licensed analogues. Actual translated and withheld image evaluation required.'};(d/'tree-envelope-736-public.json').write_text(json.dumps(rep,indent=2));print('736',rep,flush=True)
