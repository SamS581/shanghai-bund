"""Investigate distinct residual floating roof after removing the confirmed
bad 12-vertex generic block. Training-only source rays, no selected scene
mutation, locate exact component and compare footprint to removed block."""
import bpy,numpy as np,json,runpy,collections
from pathlib import Path
from mathutils import Vector
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene
before=json.load(open(R/'original-corridor-sixth-forward-proxy-component-audit-private.json'));selected=json.load(open(R/'original-corridor-sixth-forward-proxy-selected-private.json'));old=next(v for v in before['components'] if v['root'] in selected['roots']);print('removed proxy extent',old['extent'],flush=True)
q=runpy.run_path(str(root/'build_signal_original_corridor_forward_proxy_cleanup_2004.py'))['build']();print(q,flush=True)
C={q['row']:q for q in json.load(open(R/'original-corridor-sixth-forward-train-cameras-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
src=json.load(open(R/'original-corridor-sixth-forward-visible-training-labels-private.json'));dep=bpy.context.evaluated_depsgraph_get();rays=[]
for v in src['rays']:
 if v.get('object')!='1651 mapped city proxy context':continue
 row=v['row'];q=C[row];assert q['part']=='train';M=np.asarray(q['cameraFrame']);orig=Vector(B@np.asarray(q['cameraLocalM']));x,y=v['xy'];direction=Vector(B@M.T@np.r_[(np.array([x,y])-q['principal'])/q['focalPx'],1.]);direction.normalize()
 hit,l,n,ix,o,m=s.ray_cast(dep,orig,direction,distance=3000);rec=dict(row=row,xy=[x,y],sourceTrainingLabel=v['sourceTrainingLabel'],hit=bool(hit))
 if hit:rec.update(object=o.name,distanceM=(l-orig).length,world=list(l),faceIndex=ix)
 rays.append(rec)
print('residual hits',collections.Counter(v.get('object')for v in rays),flush=True)
out=[]
for name,rr in __import__('itertools').groupby(sorted([v for v in rays if v.get('object')],key=lambda q:q['object']),key=lambda q:q['object']):
 rr=list(rr);o=bpy.data.objects.get(name)
 if not o or o.type!='MESH':continue
 if 'mapped' not in name.lower() and 'proxy' not in name.lower():continue
 m=o.data;n=len(m.vertices);parent=list(range(n))
 def rt(a):
  while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
  return a
 for e in m.edges:
  a,b=e.vertices;aa=rt(a);bb=rt(b)
  if aa!=bb:parent[bb]=aa
 groups=collections.defaultdict(list)
 for i in range(n):groups[rt(i)].append(i)
 W=np.asarray([list(o.matrix_world@x.co)for x in m.vertices]);hits=collections.defaultdict(list)
 for v in rr:
  ix=v['faceIndex']
  if 0<=ix<len(m.polygons):hits[rt(m.polygons[ix].vertices[0])].append(v)
 for k,xx in hits.items():
  ids=groups[k];p=W[ids];a=p.min(0);b=p.max(0);nrows=sorted({x['row']for x in xx});labs=collections.Counter(x['sourceTrainingLabel']for x in xx);r=dict(object=name,meshVertices=n,root=k,vertices=ids,center=((a+b)/2).tolist(),extent=(b-a).tolist(),trainingRows=nrows,labelCounts=dict(labs),observations=len(xx),medianDistanceM=float(np.median([q['distanceM']for q in xx])));out.append(r);print({a:b for a,b in r.items()if a not in ('vertices','center')},flush=True)
(R/'original-corridor-sixth-forward-residual-roof-audit-private.json').write_text(json.dumps(dict(rays=rays,components=out,removedFirst=old['root']),indent=2))
