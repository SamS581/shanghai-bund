"""Apply the same source-constrained in-plane correction to local physical
facade relief and its exact sharp texture. Keep wall plane, corners, other
buildings, roots and navigation fixed. Reversible trial only."""
from pathlib import Path
import bpy,sys,numpy as np,json,hashlib
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];q=np.load(R/'asia-club-wall0-relief-compact-warp-private.npz');flow=q['flow'];origin=q['origin'];du=q['du'];dv=q['dv'];normal=q['normal'];s=bpy.context.scene;o=s.objects['1651 Asia and Club licensed reference geometry'];m=o.data;M=np.array(o.matrix_world,dtype=np.float64);inv=np.array(o.matrix_world.inverted(),dtype=np.float64)
p=np.empty(len(m.vertices)*3,np.float32);m.vertices.foreach_get('co',p);p=p.reshape(-1,3);W=p@M[:3,:3].T+M[:3,3];rel=W-origin;u=rel@du/(du@du);v=rel@dv/(dv@dv);depth=np.abs(rel@normal)
valid=(u>0)&(u<1)&(v>0)&(v<1)&(depth<4.5);I=np.flatnonzero(valid)
a=np.clip(u[I]*256,0,255.9999);b=np.clip(v[I]*256,0,255.9999);x=a.astype(int);y=b.astype(int);f=(a-x)[:,None];g=(b-y)[:,None];val=(flow[y,x]*(1-f)+flow[y,x+1]*f)*(1-g)+(flow[y+1,x]*(1-f)+flow[y+1,x+1]*f)*g
weight=np.clip((4.5-depth[I])/2.5,0,1);weight=weight*weight*(3-2*weight);delta=(val[:,0,None]*du+val[:,1,None]*dv)*weight[:,None]
change=np.linalg.norm(delta,axis=1)>.003;idx=I[change];W[idx]+=delta[change];new=(W[idx]@inv[:3,:3].T+inv[:3,3]).astype(np.float32);p[idx]=new;m.vertices.foreach_set('co',p.ravel());m.update()
material=bpy.data.materials['1651 178410323 wall2 observed dusk atlas'];n=next(x for x in material.node_tree.nodes if x.type=='TEX_IMAGE' and x.image);im=bpy.data.images.load(str(R/f'asia-club-wall0-relief-{mode}-compact-warped-private.png'),check_existing=False);im.pack();n.image=im
h=hashlib.sha256(p.tobytes()).hexdigest();rep={'limits':'Local in-plane physical relief vertex correction plus matching texture warp; existing base wall plane edges fixed; no source-depth displacement applied.','object':o.name,'changedVertices':len(idx),'maxActualVertexMovementM':float(np.max(np.linalg.norm(delta[change],axis=1)))if len(idx)else 0.,'geometryCoordinateSHA256':h,'mode':mode,'materialName':material.name}
(R/f'asia-club-wall0-relief-{mode}-compact-trial-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-asia-club-relief-compact-1999-trial.blend'))
