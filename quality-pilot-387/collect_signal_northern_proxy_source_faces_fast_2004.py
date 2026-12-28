"""Ray-gate actual training-photo colors by visible physical mapped context
facades. Batch scene-wide support acquisition, no reserved photos, no source
geometry or private images published. Existing scene is read-only."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from PIL import Image
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';J=R.parent;C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cs={v['row']:v for v in json.load(open(R/'northern-west-extended-camera-private.json'))};Q=json.load(open(R/'northern-west-extended-roof-tracks-private.json'));off={int(i):np.array(v)for i,v in Q['independentAnchorOffsets'].items()};D=json.load(open(R/'west-dual-anchor-differential-private.json'));corr={int(i):v for i,v in D['corrections'].items()};s=bpy.context.scene;s.frame_set(85);bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();obj=bpy.data.objects['1651 mapped city proxy context'];V=np.asarray([tuple(obj.matrix_world@v.co)for v in obj.data.vertices]);rows=[];faces=[];pts=[];cols=[];by={};tree=BVHTree.FromPolygons([Vector(v)for v in V],[tuple(f.vertices)for f in obj.data.polygons],all_triangles=False);parts=R/'proxy-ray-checkpoints';parts.mkdir(exist_ok=True)
# Do not sample reserved source rows or already-photo-textured new buildings.
for i,c in cs.items():
 if c['part']!='training' or i not in corr:continue
 chk=parts/f'row{i}.npz'
 if chk.exists():
  z=np.load(chk);nr=len(z['face']);rows.extend([i]*nr);faces.extend(z['face'].tolist());pts.extend(z['world'].tolist());cols.extend(z['rgb'].tolist());by[i]=nr;print('restored completed source',i,nr,flush=True);continue
 localfaces=[];localpts=[];localcols=[]
 im=np.asarray(Image.open(R/f'{c["prefix"]}-{c["part"]}{i}-private.jpg').convert('RGB')).astype(np.float32)/255;Y,X=np.mgrid[145:330:5,260:1450:5];rgb=im[Y,X];lum=rgb.mean(-1);chrom=rgb.max(-1)-rgb.min(-1);valid=(lum>.13)&(lum<.83)&(chrom<.32)&~((rgb[...,0]>.64)&(rgb[...,0]-rgb[...,2]>.13));X=X[valid].astype(float);Y=Y[valid].astype(float);rgb=rgb[valid];d=corr[i];den=d['xMagnolia']-d['xClock'];dx,dy=d['relativeDx'],d['relativeDy'];u0=(X-d['xMagnolia']*dx/den)/(1-dx/den);w=(d['xMagnolia']-u0)/den;v0=Y-w*dy;u=u0-off[i][0];v=v0-off[i][1];ray=np.stack([(u-c['principal'][0])/c['focalPx'],(v-c['principal'][1])/c['focalPx'],np.ones_like(u)],-1)@np.array(c['cameraFrame']);ray=ray[:,[0,2,1]]*[1,-1,1];ray/=np.linalg.norm(ray,axis=-1,keepdims=True);origin=Vector(C[i][[0,2,1]]*[1,-1,1]);hits=0
 for k,direction in enumerate(ray):
  di=Vector(direction);pp,nn,ii,distance=tree.ray_cast(origin,di,3000)
  if pp is None or ii is None or abs(nn.z)>.30 or distance<120:continue
  # Only these target-proxy candidates require actual whole-scene
  # first-hit occlusion verification.
  ok,p,n,idx,o,ma=s.ray_cast(deps,origin,di,distance=distance+.05)
  if not ok or o.name!=obj.name or idx<0 or idx>=len(obj.data.polygons)or abs(n.z)>.30 or (p-origin).length<120:continue
  rows.append(i);faces.append(idx);pts.append(tuple(p));cols.append(rgb[k]);localfaces.append(idx);localpts.append(tuple(p));localcols.append(rgb[k]);hits+=1
 np.savez_compressed(chk,face=np.asarray(localfaces,np.int32),world=np.asarray(localpts,np.float32).reshape(-1,3),rgb=np.asarray(localcols,np.float32).reshape(-1,3));by[i]=hits;print('training source',i,'visible mapped façade samples',hits,flush=True)
assert len(faces)>1000
F=np.asarray(faces,np.int32);P=np.asarray(pts,np.float32);R0=np.asarray(rows,np.int32);rgb=np.asarray(cols,np.float32);np.savez_compressed(R/'northern-proxy-facade-training-rays-private.npz',face=F,world=P,rows=R0,rgb=rgb)
out={}
for i in np.unique(F):
 f=obj.data.polygons[int(i)];v=V[list(f.vertices)];n=f.normal;worldn=np.asarray(obj.matrix_world.to_3x3()@n);u=np.cross(worldn,[0,0,1.]);u/=max(np.linalg.norm(u),1e-8);xmin,xmax=(v@u).min(),(v@u).max();zmin,zmax=v[:,2].min(),v[:,2].max();
 if xmax-xmin<.6 or zmax-zmin<.6:continue
 out[int(i)]=dict(horizontal=u.tolist(),uBounds=[float(xmin),float(xmax)],zBounds=[float(zmin),float(zmax)],vertices=v.tolist(),material=obj.data.materials[f.material_index].name,trainingViewCount=len(np.unique(R0[F==i])),samples=int((F==i).sum()))
(R/'northern-proxy-facade-face-audit-private.json').write_text(json.dumps(out,indent=2));print('total',len(F),'faces',len(out),'views',by,flush=True)

