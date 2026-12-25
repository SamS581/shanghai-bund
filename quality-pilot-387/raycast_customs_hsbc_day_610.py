"""Exact source-camera visibility of the existing authored physical city.
Ray cast through the same physical mesh triangles used by final render,
using source calibration. This is a synthetic occlusion/depth cache, not
observed stereo depth, and avoids projecting one source through nearer
physical buildings."""
import bpy,json,numpy as np,time
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';out=p/'customs-hsbc-day-610';cfg=json.load(open(out/'manifest.json'));city=sorted([o for o in bpy.data.objects if o.type=='MESH' and not o.hide_render and o.name.startswith(('solid east context','solid building ','landmark ','solid north context','solid south context','solid south spire','corrected clock face','measured pearlLandmark','measured upperLandmarks','measured eastFacadeLandmarks','Shanghai Tower physical','SWFC physical','Jin Mao physical','Pearl support'))],key=lambda o:o.name)
V=[];F=[];ids=[];objectNames={};nvert=0;start=time.time()
for o in city:
 i=int(o.pass_index) if o.name.startswith(('landmark 178407318 part','landmark 178407325 part')) else 0
 me=o.data;me.calc_loop_triangles();v=np.empty(len(me.vertices)*3,'f4');me.vertices.foreach_get('co',v);v=v.reshape(-1,3);M=np.asarray(o.matrix_world);v=v@M[:3,:3].T+M[:3,3];f=np.empty(len(me.loop_triangles)*3,'i4');me.loop_triangles.foreach_get('vertices',f);f=f.reshape(-1,3);V.extend(v.tolist());F.extend((f+nvert).tolist());ids.extend([i]*len(f));nvert+=len(v);
 if i>0:objectNames[o.name]=i
assert len(city)<65535;ids=np.asarray(ids,'u2');print('objects',len(city),'vertices',len(V),'triangles',len(F),flush=True)
bvh=BVHTree.FromPolygons(V,F,all_triangles=True);del V,F
reports=[]
for s in cfg['sources']:
 t=time.time();W=min(768,s['imageSize'][0]);H=round(W*s['imageSize'][1]/s['imageSize'][0]);K=np.asarray(s['intrinsicsNormalized']);R=np.asarray(s['rotationWorldToCamera']);C=np.asarray(s['cameraWorldM']);origin=Vector((C[0],-C[2],C[1]));y,x=np.mgrid[:H,:W].astype('f4');r=np.stack([((x+.5)/W-K[2])/K[0],((y+.5)/H-K[3])/K[1],np.ones_like(x)],-1)@R;B=np.stack([r[...,0],-r[...,2],r[...,1]],-1);B/=np.linalg.norm(B,axis=-1,keepdims=True)
 D=np.full(H*W,3500.,'f4');I=np.zeros(H*W,'u2')
 for j,v in enumerate(B.reshape(-1,3)):
  hit,normal,face,dist=bvh.ray_cast(origin,Vector(v),3500.)
  if hit is not None:D[j]=dist;I[j]=ids[face]
 D=D.reshape(H,W);I=I.reshape(H,W);allowed=set(i for name,i in objectNames.items() if name.startswith('landmark '+('178407318' if s['target']=='customs' else '178407325')+' part'));I[~np.isin(I,list(allowed))]=0;np.savez_compressed(out/(s['key']+'-visibility.npz'),distance=D,objectId=I)
 reports.append({'key':s['key'],'size':[W,H],'hitPixels':int((I>0).sum()),'distinctObjects':int(len(np.unique(I[I>0]))),'seconds':time.time()-t});print(reports[-1],flush=True)
(out/'visibility-report.json').write_text(json.dumps({'objectNames':objectNames,'totalObjects':len(city),'geometryTriangles':len(ids),'sources':reports,'limits':'Rendered authored physical mesh ray hit depths and object IDs. Synthetic visibility, not independent measured depth.'},indent=2))
