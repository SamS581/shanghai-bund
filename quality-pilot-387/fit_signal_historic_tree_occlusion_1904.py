"""Fit only two inferred tree scales at fixed supported roots against training-visible masonry and foliage.
Exact local mesh BVH against candidate transforms; independently held-out photos unused.
"""
import bpy,numpy as np,json,collections,time
from pathlib import Path
from mathutils import Vector,Matrix
from mathutils.bvhtree import BVHTree
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-historic-occlusion-1902';A=J/'signal-forward-source-1868'
scene=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get()
plan=json.load(open(J/'signal-forward-canopy-near-refined-1892/canopy-refinement-public.json'));rows=json.load(open(O/'ray-hits-private.json'));cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};targets=[plan['placements'][1],plan['placements'][2]]
names={n for p in targets for n in p['objects']};N=len(rows);bvh={};M={};bounds={}
for n in names:
 ob=bpy.data.objects[n];me=ob.data;assert ob.type=='MESH'
 if me.name not in bvh:
  verts=[v.co.copy() for v in me.vertices];faces=[list(p.vertices)for p in me.polygons];bvh[me.name]=BVHTree.FromPolygons(verts,faces,all_triangles=False);a=np.array(verts);bounds[me.name]=(a.min(0),a.max(0))
 M[n]=np.array(ob.matrix_world,dtype=np.float64)
def w(p):return np.array([p[0],-p[2],p[1]])
def frame(i):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);return C,f,r,u,q
frames={i:frame(i)for i in {r['row']for r in rows}};Cs=[];Ds=[];staticDist=[];staticTree=[];baselineTree=[];ids=[];truth=[]
def tree(n):return any(k in n.lower()for k in ['leaves','branches','foliage','canopy','tree','vegetation'])
for r in rows:
 C,f,R,u,q=frames[r['row']];x,y=r['xy'];d=f+(x-(q['W']-1)/2)*R/q['F']-(y-(q['H']-1)/2)*u/q['F'];d/=np.linalg.norm(d);Cs.append(w(C));Ds.append(w(d));ids.append(r['row']);truth.append(r['type']=='foliage');baselineTree.append(tree(r['object']));staticDist.append(np.linalg.norm(np.array(r['hitXYZ'])-C)if r['hitXYZ']is not None else 450.);staticTree.append(tree(r['object']))
Cs=np.array(Cs);Ds=np.array(Ds);staticDist=np.array(staticDist);staticTree=np.array(staticTree);baselineTree=np.array(baselineTree);ids=np.array(ids);truth=np.array(truth)
# Hide target object instances from the scene ray audit; their original local BVHs remain available.
for n in names:
 ob=bpy.data.objects[n];ob.hide_set(True);ob.hide_render=True
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();redo=[k for k,r in enumerate(rows)if r['object']in names];wrong=0
for k in redo:
 hit,p,no,face,ob,mat=scene.ray_cast(dg,Vector(Cs[k]),Vector(Ds[k]),distance=450)
 name=ob.name if hit else 'none';wrong+=name in names;staticDist[k]=np.linalg.norm(np.array(p)-Cs[k])if hit else 450.;staticTree[k]=tree(name)
assert wrong==0,f'targets still visible to static ray cast: {wrong}'
print('static rays',len(redo),'of',N,flush=True)
def calc(p,xy,z):
 root=w([p['rootXZ'][0],p['rootY'],p['rootXZ'][1]]);out=np.full(N,1e6);S=np.diag([xy,xy,z,1.]);S[:3,3]=root-S[:3,:3]@root
 for name in p['objects']:
  ob=bpy.data.objects[name];me=ob.data;B=bvh[me.name];lo,hi=bounds[me.name];inv=np.linalg.inv(S@M[name]);C=Cs@inv[:3,:3].T+inv[:3,3];D=Ds@inv[:3,:3].T
  # Physical local ray-box pruning; parameter t remains in world meters.
  d=np.where(abs(D)>1e-10,D,np.copysign(1e-10,D+1e-20));a=(lo-C)/d;b=(hi-C)/d;t0=np.minimum(a,b).max(1);t1=np.maximum(a,b).min(1);cand=np.nonzero((t1>=np.maximum(t0,0))&(t0<np.minimum(out,staticDist)))[0]
  for k in cand:
   norm=np.linalg.norm(D[k]);v,no,face,dist=B.ray_cast(Vector(C[k]),Vector(D[k]/norm),float(min(out[k],staticDist[k])*norm))
   if v is not None:out[k]=min(out[k],float(dist)/norm)
 return out
# Candidate grid chosen before inspecting reserves; root fixed, moderate scale range only.
options=[(xy,z)for xy in [1.,.94,.88,.82]for z in [1.,.95,.90,.85,.80,.75,.70]]
D=[]
for p in targets:
 cache=[]
 for xy,z in options:
  cache.append(calc(p,xy,z))
 D.append(np.array(cache));print('BVH grid',p['objects'][0],len(cache),flush=True)
def evaluate(pred):
 per=[]
 for i in np.unique(ids):
  for typ in [False,True]:
   mask=(ids==i)&(truth==typ)
   if mask.sum()>5:per.append(float((pred[mask]==truth[mask]).mean()))
 return float(np.mean(per)),int((pred&~truth).sum()),int((~pred&truth).sum()),int((pred&truth).sum())
def pred(i,j):return staticTree | (np.minimum(D[0][i],D[1][j])<staticDist)
base=evaluate(pred(0,0));agreement=float((pred(0,0)==baselineTree).mean());assert agreement>.98,(base,agreement)
# Penalize excessive scale changes; prevent large foliage classification degradation.
results=[]
for i,opt1 in enumerate(options):
 for j,opt2 in enumerate(options):
  p=pred(i,j);score,fp,fn,tp=evaluate(p);reg=.022*(sum(1-x for x in opt1)+sum(1-x for x in opt2));rank=score-reg
  if tp<base[3]*.92:continue
  results.append((rank,score,fp,fn,tp,i,j))
results.sort(reverse=True);best=results[0];i,j=best[-2:];result={'limits':'Root-fixed moderate scale fit using six training photograph color masks; exact mesh BVH ray hits. Masks are approximate, foliage can be misclassified. No reserve fitting. Candidate requires independent render check.','baseline':{'macroAccuracy':base[0],'falseFoliage':base[1],'missedFoliage':base[2],'trueFoliage':base[3]},'baselineBVHAgreement':agreement,'sampleCount':N,'staticRayChecks':len(redo),'selected':{'macroAccuracy':best[1],'falseFoliage':best[2],'missedFoliage':best[3],'trueFoliage':best[4],'scales':[{'objects':p['objects'],'rootXZ':p['rootXZ'],'rootY':p['rootY'],'xyScale':options[k][0],'zScale':options[k][1]}for p,k in zip(targets,[i,j])]},'top10':[{'rank':a,'macroAccuracy':b,'falseFoliage':c,'missedFoliage':d,'trueFoliage':e,'scales':[options[f],options[g]]}for a,b,c,d,e,f,g in results[:10]]}
(O/'tree-fit-public.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
