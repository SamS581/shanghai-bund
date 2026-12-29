"""Bounded vegetation geometry-only silhouette audit. Cache one BVH per unique
leaf/mesh asset and reuse every ray hit across predeclared density variants.
Source masks/heldouts and gates unchanged from CP1294. This is an opaque
geometric silhouette proxy, not exact rendered leaf alpha or full-scene visibility."""
import bpy,numpy as np,json
from pathlib import Path
from PIL import Image
from mathutils import Vector,Matrix
from mathutils.bvhtree import BVHTree
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
C=json.loads((R/'original-corridor-middle-west-canopy-cameras-private.json').read_text());A=json.loads((R/'original-corridor-middle-canopy-cache-inventory-private.json').read_text())
names=[q['name']for q in A['objects']if q['name'].startswith('2004 additional mature canopy foliage ') and not q['hiddenRender']];assert len(names)==18
cache={};instances=[];exactRaySpotCheck=[]
def instance(name,mesh,matrix,layer):
 k=mesh.as_pointer()
 if k not in cache:
  verts=np.empty(len(mesh.vertices)*3,dtype=np.float32);mesh.vertices.foreach_get('co',verts);v=verts.reshape(-1,3);bounds=(v.min(0),v.max(0));faces=[tuple(p.vertices)for p in mesh.polygons];bv=BVHTree.FromPolygons(v.tolist(),faces,all_triangles=all(len(p)==3 for p in faces));cache[k]=(bv,*bounds);print('unique mesh',mesh.name,len(v),len(faces),flush=True)
 bv,lo,hi=cache[k];M=np.asarray(matrix.inverted(),dtype=float);instances.append((name,layer,bv,lo,hi,M))
for q in A['objects']:
 if q['hiddenRender'] or not any(k in q['name'].lower()for k in ('canopy','foliage','leaf','shrub','vegetation','broadleaf','tree')):continue
 o=bpy.data.objects[q['name']];layer=int(o.name.rsplit('-',1)[1])if o.name in names else None
 if o.type=='MESH':instance(o.name,o.data,o.matrix_world,layer)
 elif o.instance_type=='COLLECTION' and o.instance_collection:
  col=o.instance_collection
  for child in col.all_objects:
   if child.type!='MESH' or child.hide_render:continue
   mat=o.matrix_world@Matrix.Translation(-col.instance_offset)@child.matrix_world;instance(o.name,child.data,mat,layer)
print('instances',len(instances),'unique meshes',len(cache),flush=True)
def measure(q):
 role=q['role'];row=q['row'];L=np.array(Image.open(R/f'original-corridor-middle-west-canopy-{row}-{role}-labels-private.png'));h,w=L.shape;ys,xs=np.mgrid[6:h:12,6:w:12];p=np.stack([xs,ys],-1).reshape(-1,2);label=L[p[:,1],p[:,0]];ok=np.isin(label,[2,8,10]);p=p[ok];label=label[ok];r=np.c_[(p+.5-q['principal'])/q['focalPx'],np.ones(len(p))]@np.asarray(q['cameraFrame'])@B.T;r/=np.linalg.norm(r,axis=-1,keepdims=True);O=np.asarray(q['cameraLocalM'])@B.T;part=[np.zeros(len(r),bool)for _ in range(4)];hits={}
 for name,layer,bv,lo,hi,M in instances:
  org=M[:3,:3]@O+M[:3,3];d=r@M[:3,:3].T;norm=np.linalg.norm(d,axis=1);d/=np.maximum(norm[:,None],1e-8);den=np.where(abs(d)<1.e-10,np.copysign(1.e-10,d+1.e-12),d);t0=(lo-org)/den;t1=(hi-org)/den;near=np.max(np.minimum(t0,t1),axis=1);far=np.min(np.maximum(t0,t1),axis=1);J=np.where((far>=np.maximum(near,0))&(near<90*norm)&(far>0))[0]
  if not len(J):continue
  a=part[0 if layer is None else layer+1];orgv=Vector(org)
  for j in J:
   hit,normal,face,dist=bv.ray_cast(orgv,Vector(d[j]),float(min(90*norm[j],far[j]+.03)))
   if hit is not None:a[j]=True
  hits[name]=hits.get(name,0)+len(J)
 V=label==8;N=(label==2)|(label==10);result=[]
 if role=='train' and row==78:
  # Small deterministic full-scene spot check: compare exact visible object hit
  # category to geometry-only vegetation silhouette, not used in fit/selection.
  scene=bpy.context.scene;dep=bpy.context.evaluated_depsgraph_get();base=np.logical_or.reduce(part);sample=np.linspace(0,len(r)-1,24,dtype=int)
  for j in sample:
   h,loc,no,i,o,M=scene.ray_cast(dep,Vector(O),Vector(r[j]),distance=90.);name=o.name.lower()if h else '';veg=bool(h and any(k in name for k in ('canopy','foliage','leaf','shrub','vegetation','jacaranda','broadleaf','tree')) and not any(k in name for k in ('seat','wall','stone','paving')))
   exactRaySpotCheck.append(dict(geometryOnly=bool(base[j]),actualSceneVegetation=veg))
  print('exact ray spot check',sum(q['geometryOnly']==q['actualSceneVegetation']for q in exactRaySpotCheck),len(exactRaySpotCheck),flush=True)
 for removed in range(4):
  hit=np.logical_or.reduce(part[:4-removed]);result.append(dict(row=row,role=role,sourceVegetation=int(V.sum()),sourceSkyOrBuilding=int(N.sum()),correctVegetation=int((hit&V).sum()),falseVegetationOcclusion=int((hit&N).sum()),vegetationRecall=float((hit&V).sum()/max(1,V.sum())),skyBuildingFalseOcclusion=float((hit&N).sum()/max(1,N.sum()))))
 print(role,row,'samples',len(r),[(round(x['vegetationRecall'],3),round(x['skyBuildingFalseOcclusion'],3))for x in result],flush=True)
 return result
def aggregate(rows):
 a=sum(q['sourceVegetation']for q in rows);b=sum(q['sourceSkyOrBuilding']for q in rows);return dict(vegetationRecall=sum(q['correctVegetation']for q in rows)/max(1,a),skyBuildingFalseOcclusion=sum(q['falseVegetationOcclusion']for q in rows)/max(1,b),sourceVegetationSamples=a,sourceSkyBuildingSamples=b)
# Training variants read before any reserved images. The holdout fit gate remains locked.
train=[measure(q)for q in C if q['role']=='train'];res=[dict(removedLayersPerTree=k,training=aggregate([a[k]for a in train]),rows=[a[k]for a in train])for k in range(4)];base=res[0]['training'];eligible=[q for q in res[1:]if q['training']['vegetationRecall']>=base['vegetationRecall']-.018 and q['training']['skyBuildingFalseOcclusion']<base['skyBuildingFalseOcclusion']-.008];choice=max(eligible,key=lambda q:base['skyBuildingFalseOcclusion']-q['training']['skyBuildingFalseOcclusion']-2*max(0,base['vegetationRecall']-q['training']['vegetationRecall']))if eligible else res[0];k=choice['removedLayersPerTree'];print('locked training choice',k,flush=True)
H=[measure(q)for q in C if q['role']=='holdout'];held=[dict(removedLayersPerTree=j,reserved=aggregate([a[j]for a in H]),rows=[a[j]for a in H])for j in sorted(set([0,k]))];qualified=False
if k:
 a,b=held[0]['reserved'],held[-1]['reserved'];qualified=b['vegetationRecall']>=a['vegetationRecall']-.025 and b['skyBuildingFalseOcclusion']<a['skyBuildingFalseOcclusion']-.005
rec=dict(exactScopedNames=names,trainingTrials=res,trainingSelectedRemovedLayersPerTree=k,reservedTrials=held,qualified=qualified,exactSceneSpotCheck=exactRaySpotCheck,limits='Opaque geometric silhouette proxy from exact visible vegetation assets, no full scene raycasts, no texture alpha / non-vegetation occlusion. Independent photo semantic validation necessary but actual rendered visual gate mandatory. No geometry change.')
(R/'original-corridor-middle-canopy-overlap-bvh-audit-private.json').write_text(json.dumps(rec,indent=2));print('result',k,qualified,[q['training']for q in res],[q['reserved']for q in held],flush=True)
