"""Cache-only source-semantic audit of exact six mature inferred foliage stacks.
Train variants first; choose only a meaningful false-occlusion gain with bounded
vegetation recall loss, then evaluate separately on whole held-out panoramas.
No renderer or persistent scene mutation. No source person data retained."""
import bpy,numpy as np,json
from pathlib import Path
from PIL import Image
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
C=json.loads((R/'original-corridor-middle-west-canopy-cameras-private.json').read_text());A=json.loads((R/'original-corridor-middle-canopy-cache-inventory-private.json').read_text());names=[q['name']for q in A['objects']if q['name'].startswith('2004 additional mature canopy foliage ') and not q['hiddenRender']];assert len(names)==18
names=sorted(names);objects=[bpy.data.objects[n]for n in names];original=[(o.hide_render,o.hide_get())for o in objects]
def setVariant(k):
 for o,(r,v) in zip(objects,original):
  j=int(o.name.rsplit('-',1)[1]);hide=j>=3-k;o.hide_render=r or hide;o.hide_set(v or hide)
 bpy.context.view_layer.update();return bpy.context.evaluated_depsgraph_get()
def measure(q,dep):
 row=q['row'];role=q['role'];L=np.array(Image.open(R/f'original-corridor-middle-west-canopy-{row}-{role}-labels-private.png'));h,w=L.shape;ys,xs=np.mgrid[6:h:12,6:w:12];p=np.stack([xs,ys],-1).reshape(-1,2);label=L[p[:,1],p[:,0]]
 # Omit dynamic humans, vehicles and unclassified surfaces from the source gate.
 ok=np.isin(label,[2,8,10]);p=p[ok];label=label[ok];r=np.c_[(p+.5-q['principal'])/q['focalPx'],np.ones(len(p))]@np.asarray(q['cameraFrame'])@B.T;r/=np.linalg.norm(r,axis=-1,keepdims=True);O=Vector(np.asarray(q['cameraLocalM'])@B.T)
 hit=[];namesHit={}
 for d in r:
  h,loc,n,i,o,M=s.ray_cast(dep,O,Vector(d),distance=90.)
  name=o.name.lower()if h else ''
  veg=h and any(k in name for k in ('canopy','foliage','leaf','shrub','vegetation','jacaranda','broadleaf','tree')) and not any(k in name for k in ('seat','wall','stone','paving'))
  hit.append(bool(veg))
  if veg:namesHit[o.name]=namesHit.get(o.name,0)+1
 v=np.asarray(hit);V=label==8;N=(label==2)|(label==10)
 return dict(row=row,role=role,sourceVegetation=int(V.sum()),sourceSkyOrBuilding=int(N.sum()),correctVegetation=int((v&V).sum()),falseVegetationOcclusion=int((v&N).sum()),vegetationRecall=float((v&V).sum()/max(1,V.sum())),skyBuildingFalseOcclusion=float((v&N).sum()/max(1,N.sum())),hitObjectCounts=namesHit)
def aggregate(rows):
 a=sum(q['sourceVegetation']for q in rows);b=sum(q['sourceSkyOrBuilding']for q in rows);return dict(vegetationRecall=sum(q['correctVegetation']for q in rows)/max(1,a),skyBuildingFalseOcclusion=sum(q['falseVegetationOcclusion']for q in rows)/max(1,b),sourceVegetationSamples=a,sourceSkyBuildingSamples=b)
train=[q for q in C if q['role']=='train'and q['row'] in (74,76,78,80,82,84,86,88,90,94)];hold=[q for q in C if q['role']=='holdout'];res=[]
for k in range(4):
 dep=setVariant(k);rows=[measure(q,dep)for q in train];a=aggregate(rows);res.append(dict(removedLayersPerTree=k,training=a,rows=rows));print('training variant',k,a,flush=True)
base=res[0]['training'];eligible=[q for q in res[1:] if q['training']['vegetationRecall']>=base['vegetationRecall']-.018 and q['training']['skyBuildingFalseOcclusion']<base['skyBuildingFalseOcclusion']-.008]
choice=max(eligible,key=lambda q:base['skyBuildingFalseOcclusion']-q['training']['skyBuildingFalseOcclusion']-2*max(0,base['vegetationRecall']-q['training']['vegetationRecall'])) if eligible else res[0]
k=choice['removedLayersPerTree'];held=[]
for j in sorted(set([0,k])):
 dep=setVariant(j);rows=[measure(q,dep)for q in hold];held.append(dict(removedLayersPerTree=j,reserved=aggregate(rows),rows=rows));print('reserved variant',j,aggregate(rows),flush=True)
for o,(r,v)in zip(objects,original):o.hide_render=r;o.hide_set(v)
bpy.context.view_layer.update();qualified=False
if k:
 a,b=held[0]['reserved'],held[-1]['reserved'];qualified=b['vegetationRecall']>=a['vegetationRecall']-.025 and b['skyBuildingFalseOcclusion']<a['skyBuildingFalseOcclusion']-.005
rec=dict(exactScopedNames=names,trainingTrials=res,trainingSelectedRemovedLayersPerTree=k,reservedTrials=held,qualified=qualified,limits='Source-semantic ray visibility audit only. No mesh or material modification, no rendered photo accuracy claim; removal of whole inferred layer allowed only if source support retained.')
(R/'original-corridor-middle-canopy-overlap-audit-private.json').write_text(json.dumps(rec,indent=2));print('selected',k,'qualified',qualified,flush=True)
