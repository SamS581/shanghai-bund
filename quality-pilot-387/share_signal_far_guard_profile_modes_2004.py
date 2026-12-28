"""Transfer exact source-profile guard and bounded connected deck from dusk.
Recheck lower support and actual upper rail base probes in each lighting
mode. Original route, existing physical guards and native paving untouched."""
import bpy,numpy as np,json,sys
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];assert mode in ('day','night')
s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();edge='2004 source-anchored bounded upper guard edge infill';prefix='2004 source profile far guard ';stone=bpy.data.materials['1718 inferred warm-neutral bounded retaining support'];granite=bpy.data.materials['2003 source-informed upper deck granite slabs']
with bpy.data.libraries.load(str(R/'signal-dusk-upper-deck-far-guard-profile-2004-trial.blend'),link=False)as(src,dst):
 names=[n for n in src.objects if n==edge or n.startswith(prefix)];assert len(names)==22,len(names);assert all(n not in bpy.data.objects for n in names);dst.objects=names
objects=dst.objects;assert all(x is not None for x in objects);e=next(x for x in objects if x.name==edge);m=e.data
P=np.array([list(e.matrix_world@p.center) for p in m.polygons if p.material_index==0]);good=0
for x,y,z in P:
 loc=Vector((x,y,z+.5))
 for _ in range(30):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=9)
  if not hit:break
  if o.type=='MESH'and n.z>.65 and 0<=i<len(o.data.polygons):
   mi=o.data.polygons[i].material_index;mat=o.data.materials[mi]if mi<len(o.data.materials)else None
   if mat and l.z<z-1.3 and any(k in mat.name for k in ('inferred local pale plaza backing','lower stone and city land','mapped footway stone backing')):good+=1;break
  loc=l+Vector((0,0,-.025))
assert good==len(P),(good,len(P))
m.materials[0]=granite;m.materials[1]=stone
for o in objects:s.collection.objects.link(o)
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get()
D=json.loads((R/'northern-landward-stair-rail-fit-private.json').read_text());G=np.load(R/'northern-landward-upper-deck-source-support-private.npz');N=G['N'];base=[np.array(D[k]['point'])for k in ('baseLeft','baseRight')];W=lambda p:Vector((p[0],-p[2],p[1]));supports=[]
for t in np.linspace(.05,.95,7):
 p=base[0]*(1-t)+base[1]*t;p[[0,2]]-=.20*N;loc=W(p+np.array([0,.7,0]))
 for _ in range(25):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=7)
  if not hit:break
  if n.z>.65 and abs(l.z-p[1])<.30 and any(k in o.name.lower() for k in ('deck','upper path','promenade','paving','plaza','walk','upper guard edge infill')):supports.append(float(l.z-p[1]));break
  loc=l+Vector((0,0,-.025))
assert len(supports)>=5,('actual edge support missing',len(supports))
rep={'mode':mode,'exactAppendedObjects':len(objects),'actualLowerSupportTopFaces':len(P),'actualLowerSupportMatches':good,'actualUpperDeckSupportProbesMatched':len(supports),'limits':'Exact dusk geometry and mode-correct existing stone materials. No safety certification; no route or original guard changes.'};(R/f'northern-upper-deck-far-guard-profile-{mode}-support-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-upper-deck-far-guard-profile-2004-trial.blend'),compress=False)
