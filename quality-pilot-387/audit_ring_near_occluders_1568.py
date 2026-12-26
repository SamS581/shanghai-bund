"""Actual ray first-visible object audit at the 1562 ring eye camera.
Diagnose foreground distorted legacy meshes; no automatic deletions."""
import bpy,json,math,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_ring_island_ifc_1562.py').read_text();exec(compile(src.split("print('1562 towers")[0],'physical_ring_1562','exec'));mode(True);C0=np.array([cx-30.,Y+1.65,cz-math.sqrt(R0*R0-30**2)]);fw=np.array([1063.,32.,93.])-C0;fw/=np.linalg.norm(fw);v0=world(fw);r0=v0.cross(Vector((0,0,1)));r0.normalize();u0=r0.cross(v0);W,H=12,9;f=W*22./36;dg=bpy.context.evaluated_depsgraph_get();objmap=np.zeros((H,W),'i4');names=[];count={}
for y in range(H):
 for x in range(W):
  D=v0+(x+.5-W/2)/f*r0+(H/2-y-.5)/f*u0;D.normalize();pos=world(C0)
  for _ in range(20):
   hit,pt,nn,idx,obj,_=s.ray_cast(dg,pos,D,distance=20000)
   if not hit:break
   if obj.hide_render:pos=pt+D*.04;continue
   break
  n=obj.name if hit else 'sky'
  if n not in names:names.append(n)
  if x==W//2:print('ray row',y,'center hit',n,flush=True)
  objmap[y,x]=names.index(n);count[n]=count.get(n,0)+1
rep={'cameraWorldM':C0.tolist(),'grid':[W,H],'firstVisibleObjects':dict(sorted(count.items(),key=lambda q:-q[1])),'limits':'Actual ray test from candidate walking height, excludes render-hidden geometry, first geometric hit may be transparent. No automatic edits.'};O.mkdir(exist_ok=True);(O/'ring-1568-occluder-public.json').write_text(json.dumps(rep,indent=2));np.savez_compressed(O/'ring-1568-occluder-map.npz',objectIndex=objmap,names=np.array(names));print(rep,flush=True)
