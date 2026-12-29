"""Find detached same-height roof triangles geometrically tied to the
training-contradicted generic proxy block. No scene save or permanent edit."""
import bpy,numpy as np,json,runpy,collections
from pathlib import Path
root=Path.cwd()/'quality-pilot-387';R=root/'journey-expansion-1493/signal-near-rail-1967'
D=json.load(open(R/'original-corridor-sixth-forward-proxy-component-audit-private.json'));S=json.load(open(R/'original-corridor-sixth-forward-proxy-selected-private.json'));q=next(v for v in D['components'] if v['root'] in S['roots'])
o=bpy.data.objects[D['object']];W=np.asarray([list(o.matrix_world@v.co)for v in o.data.vertices]);body=W[q['vertices']];top=body[abs(body[:,2]-body[:,2].max())<.015];lo=body.min(0);hi=body.max(0)
runpy.run_path(str(root/'build_signal_original_corridor_forward_proxy_cleanup_2004.py'))['build']()
m=o.data;n=len(m.vertices);parent=list(range(n))
def rt(a):
 while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
 return a
for e in m.edges:
 a,b=e.vertices;aa=rt(a);bb=rt(b)
 if aa!=bb:parent[bb]=aa
groups=collections.defaultdict(list)
for i in range(n):groups[rt(i)].append(i)
W=np.asarray([list(o.matrix_world@v.co)for v in m.vertices]);out=[]
for k,ids in groups.items():
 if not 3<=len(ids)<=30:continue
 p=W[ids];a=p.min(0);b=p.max(0)
 if abs(a[2]-hi[2])>.015 or abs(b[2]-hi[2])>.015:continue
 if np.any(a[:2]<lo[:2]-.10) or np.any(b[:2]>hi[:2]+.10):continue
 shared=int((np.linalg.norm(p[:,None,:]-top[None,:,:],axis=-1).min(1)<.05).sum())
 if shared<2:continue
 rec=dict(root=k,vertices=ids,center=((a+b)/2).tolist(),extent=(b-a).tolist(),sharedBodyTopVertices=shared);out.append(rec);print(rec,flush=True)
rays=json.load(open(R/'original-corridor-sixth-forward-residual-roof-audit-private.json'));ev={v['root']:v for v in rays['components'] if v['object']==o.name};assert all(k in {v['root']for v in out} for k in (x['root']for x in rays['components'] if x['object']==o.name and x['extent'][2]<.015 and x['labelCounts'].get('10',0)>=2))
for v in out:v['trainingSkyRays']=int(ev.get(v['root'],{}).get('labelCounts',{}).get('10',0))
(R/'original-corridor-sixth-forward-roof-footprint-private.json').write_text(json.dumps(dict(object=o.name,meshVertices=n,components=out,limits='Exact same-height disconnected cap triangles within removed proxy footprint, at least two matching former body top vertices. Only training source-supported proxy removal candidate.'),indent=2));print('matched caps',len(out),flush=True)
