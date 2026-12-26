"""Source-static unique mesh identity and conservative boundary visibility for 1176
CC0 photo masks. Not a measured stereo scan. All city blockers retained;
targets selected individually after ray intersection."""
import bpy,json,numpy as np,time
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'customs-cc0-night-1165/architecture-1195';d.mkdir(exist_ok=True);cfg=json.load(open(d.parent/'architecture-1176/manifest.json'));src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));mode_setup('night');apply_optional_mode('night',enable_near=True,enable_day_ground=True);bpy.app.driver_namespace['apply_selected_923']('night')
city=sorted([o for o in bpy.data.objects if o.type=='MESH' and not o.hide_render and o.name.startswith(('solid east context','solid building ','landmark ','solid north context','solid south context','solid south spire','corrected clock face','measured pearlLandmark','measured upperLandmarks','measured eastFacadeLandmarks','Shanghai Tower physical','SWFC physical','Jin Mao physical','Pearl support'))],key=lambda o:o.name)
targets={q['key']:[] for q in cfg['sources']};V=[];F=[];ids=[];group=[];names={};nvert=0
for o in city:
 matched=[k for k,q in enumerate(cfg['sources'],1) if o.name.startswith(tuple(q['targetPrefixes']))]
 i=(len(names)+1) if matched and o.pass_index>0 else 0;m=matched[0] if matched and i>0 else 0;me=o.data;me.calc_loop_triangles();v=np.empty(len(me.vertices)*3,'f4');me.vertices.foreach_get('co',v);v=v.reshape(-1,3);M=np.asarray(o.matrix_world);v=v@M[:3,:3].T+M[:3,3];f=np.empty(len(me.loop_triangles)*3,'i4');me.loop_triangles.foreach_get('vertices',f);f=f.reshape(-1,3);V.extend(v.tolist());F.extend((f+nvert).tolist());ids.extend([i]*len(f));group.extend([m]*len(f));nvert+=len(v)
 if m:names[o.name]={'meshUID':i,'legacyPassIndex':int(o.pass_index),'key':cfg['sources'][m-1]['key']}
print('1195 geometry',len(city),len(V),len(F),len(names),flush=True);ids=np.asarray(ids,'u2');group=np.asarray(group,'u1');bvh=BVHTree.FromPolygons(V,F,all_triangles=True);del V,F
q=cfg['sources'][0];W=1800;H=round(W*q['imageSize'][1]/q['imageSize'][0]);K=np.asarray(q['intrinsicsNormalized']);R=np.asarray(q['rotationWorldToCamera']);C=np.asarray(q['cameraWorldM']);origin=Vector((C[0],-C[2],C[1]));y,x=np.mgrid[:H,:W].astype('f4');r=np.stack([((x+.5)/W-K[2])/K[0],((y+.5)/H-K[3])/K[1],np.ones_like(x)],-1)@R;B=np.stack([r[...,0],-r[...,2],r[...,1]],-1);B/=np.linalg.norm(B,axis=-1,keepdims=True)
D=np.full(H*W,3500.,'f4');I=np.zeros(H*W,'u2');G=np.zeros(H*W,'u1')
for j,v in enumerate(B.reshape(-1,3)):
 hit,normal,face,dist=bvh.ray_cast(origin,Vector(v),3500.)
 if hit is not None:D[j]=dist;I[j]=ids[face];G[j]=group[face]
 if j%150000==0:print('1195 rays',j,flush=True)
D=D.reshape(H,W);I=I.reshape(H,W);G=G.reshape(H,W);np.savez_compressed(d/'visibility-1195-private.npz',distance=D,objectId=I,group=G)
(d/'visibility-1195-private.json').write_text(json.dumps({'objectNames':names,'totalObjects':len(city),'geometryTriangles':len(ids),'visibilitySize':[W,H],'limits':'Exact nearest authored triangle and separate unique mesh UID, preserves legacy pass indexes; no independent physical geometry claim.'},indent=2));print('1195 target hit pixels',int((I>0).sum()),flush=True)
