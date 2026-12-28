"""Three closely spaced, mutually parallel, source-corroborated marking
strips on the existing modeled roadway. Exclude isolated ambiguous fragment,
existing painted surfaces or non-road supports. No new road routing."""
import bpy,numpy as np,json,sys
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();G=np.load(R/'northern-road-paint-grid-private.npz');sp=float(G['spacing']);src=G['paint'];X,Y,Z=G['X'],G['Y'],G['Z'];seen=set();groups=[]
for i,j in map(tuple,np.argwhere(src)):
 if (i,j) in seen:continue
 q=[(i,j)];seen.add((i,j));g=[]
 while q:
  x,z=q.pop();g.append((x,z))
  for a in (-1,0,1):
   for b in (-1,0,1):
    u,v=x+a,z+b
    if 0<=u<src.shape[0] and 0<=v<src.shape[1] and src[u,v] and (u,v)not in seen:seen.add((u,v));q.append((u,v))
 groups.append(g)
groups=[g for g in groups if len(g)>=18];assert len(groups)==3
Ps=[np.array([[X[i,j],Z[i,j]] for i,j in g])for g in groups]
axes=[]
for P in Ps:
 _,_,v=np.linalg.svd(P-P.mean(0),full_matrices=False);axes.append(v[0]*np.sign(v[0,1]))
F=np.mean(axes,0);F/=np.linalg.norm(F);N=np.array([-F[1],F[0]])
assert min(abs(F@a) for a in axes)>.97
centers=np.array([P.mean(0) for P in Ps]);spacing=np.diff(np.sort(centers@N));assert np.all((spacing>1.0)&(spacing<2.0))
def w(x,z,y):return Vector((x,-z,y))
def kind(n):
 if 'physically worn white road marking' in n:return 3
 if 'mapped carriageway micro-asphalt' in n:return 2
 if any(a in n for a in ('inferred local pale plaza backing','source-informed pale plaza apron','lower stone and city land','1990 lower plaza scanned and observed dusk hybrid','1992 lower plaza inferred physical extension','1992 worn curb stone','upper deck granite')):return 1
 return 0
V0=[];faces0=[];tags=[]
for o in s.objects:
 if o.type!='MESH'or o.hide_render:continue
 tags0=[kind(m.name if m else '')for m in o.data.materials]
 if not any(tags0):continue
 me=o.evaluated_get(deps).data;me.calc_loop_triangles();off=len(V0);V0.extend([o.matrix_world@v.co for v in me.vertices])
 for tr in me.loop_triangles:
  k=tags0[tr.material_index]if tr.material_index<len(tags0)else 0
  if k:faces0.append(tuple(off+j for j in tr.vertices));tags.append(k)
tree=BVHTree.FromPolygons(V0,faces0,all_triangles=True);tags=np.array(tags)
def road(p):
 l,n,k,_=tree.ray_cast(w(*p,2.5),Vector((0,0,-1)),20)
 if l is None or n.z<.75:return None,0
 return float(l.z),int(tags[k])
V=[];faces=[];existing=0;observed=0;inferred=0;components=[]
for P,c in zip(Ps,centers):
 a=(P-c)@F;b=(P-c)@N
 # Keep the actually observed length and width; only bridge small holes.
 alo,ahi=np.quantile(a,[.02,.98]);blo,bhi=np.quantile(b,[.03,.97]);created=0
 for u in np.arange(alo,ahi,.10):
  for v in np.arange(blo,bhi,.10):
   p=c+(u+.05)*F+(v+.05)*N;near=float(np.min(np.linalg.norm(P-p,axis=1)))
   if near>.23:continue
   y,k=road(p)
   if k==3:existing+=1;continue
   if k!=2:continue
   vv=[]
   for du,dv in ((0,0),(.10,0),(.10,.10),(0,.10)):
    q=c+(u+du)*F+(v+dv)*N;z,k=road(q)
    if k!=2:break
    vv.append(tuple(w(*q,z+.017)))
   if len(vv)!=4:continue
   if np.cross(np.array(vv[1])-vv[0],np.array(vv[2])-vv[0])[2]<0:vv=vv[::-1]
   k=len(V);V.extend(vv);faces.append((k,k+1,k+2,k+3));created+=1
   if near<=.12:observed+=1
   else:inferred+=1
 components.append({'createdCells':created,'lengthM':float(ahi-alo),'widthM':float(bhi-blo),'areaM2':created*.01})
assert len(faces)>=20
m=bpy.data.meshes.new('2004 corroborated partial road paint geometry');m.from_pydata(V,[],faces);m.update();o=bpy.data.objects.new('2004 corroborated three partial roadway marking strips',m);s.collection.objects.link(o)
match=[v for v in bpy.data.materials if 'physically worn white road marking' in v.name];assert match
m.materials.append(match[0]);mode=sys.argv[-1]
rep={'corroboratedParallelComponents':3,'centerSpacingM':spacing.tolist(),'physicalPaintCells':len(faces),'physicalPaintAreaM2':len(faces)*.01,'observedNearCells':observed,'inferredSmallGapCells':inferred,'duplicateExistingMarkingCellsSkipped':existing,'components':components,'limits':'Only three matched parallel markings; no invented continuation or crossing routing. Physical surface supports and actual observation proximity retained. Solid worn existing paint material; occluded road remains unobserved.'};print(rep,flush=True);(R/f'northern-road-physical-markings-{mode}-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-northern-road-markings-2004-trial.blend'),compress=False)
