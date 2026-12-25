"""Conservative observed-sky contradiction audit: rays from three frozen
native training photos classified as visibly empty sky by hand tracing.
Count modeled solid building hits into confirmed sky, not a direct height
estimate. Actual source silhouette only, no held-out photos.
"""
import bpy,json,numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'west-context-806';d.mkdir(exist_ok=True)
M={int(q['key'][5:]):q for q in json.load(open(p/'white-facade-front-707/manifest.json'))['sources']}
# Traced conservatively above skyline in 840x560 displayed crops; avoid
# spires, flags, trees or other uncertain edges. All boundaries deliberately
# spaced at least several pixels above visible structure.
limits={
15:[(0,100),(115,100),(135,280),(200,300),(235,300),(290,300),(350,350),(395,355),(455,340),(480,360),(545,360),(600,345),(645,345),(700,350),(790,350),(839,340)],
40:[(0,210),(80,270),(120,320),(180,330),(205,288),(270,288),(310,340),(340,340),(390,350),(439,340),(460,365),(515,375),(600,380),(645,358),(685,361),(744,338),(785,315),(839,305)],
60:[(0,220),(115,220),(134,308),(175,328),(210,268),(270,268),(305,333),(350,338),(385,337),(430,337),(485,373),(535,385),(590,375),(635,360),(680,350),(720,334),(750,325),(795,305),(839,305)]
}
verts=[];faces=[];ids=[];objects=[]
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or bool(o.get('bund_replaced_by_physical',False)) or not o.name.startswith(('solid ','landmark ')):continue
 bb=np.array([o.matrix_world@Vector(v) for v in o.bound_box])
 if bb[:,0].mean()>30 or bb[:,2].max()<7:continue
 i=len(objects);objects.append({'name':o.name,'worldMin':bb.min(0).tolist(),'worldMax':bb.max(0).tolist(),'views':[]});k=len(verts);verts.extend([o.matrix_world@v.co for v in o.data.vertices])
 for q in o.data.polygons:faces.append(tuple(k+j for j in q.vertices));ids.append(i)
tree=BVHTree.FromPolygons(verts,faces,all_triangles=False);ids=np.array(ids)
def B(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
for k,line in limits.items():
 m=M[k];C=B(m['cameraWorldM']);R=np.array(m['rotationWorldToCamera']);K=np.array(m['intrinsicsNormalized']);uv=np.array(line)
 yy=np.interp(np.arange(420)*2+.5,uv[:,0],uv[:,1]);I=np.full((280,420),-1,'i4')
 for x in range(420):
  for y in range(280):
   # grid cropped to source top 960px then resized to 840x560
   su=(x*2+1)*1440/840;sv=(y*2+1)*1440/840;ray=np.array([(su/1440-K[2])/K[0],(sv/1440-K[3])/K[1],1.])@R
   v=B(ray);v.normalize();co,no,j,dis=tree.ray_cast(C,v,3000.)
   if j is not None:I[y,x]=ids[j]
 np.save(d/f'{k}-model-ids-private.npy',I)
 I[np.arange(280)[:,None]>=yy[None,:]/2]=-1
 np.save(d/f'{k}-contradiction-private.npy',I)
 for i,count in zip(*np.unique(I[I>=0],return_counts=True)):
  objects[i]['views'].append({'trainStation':k,'confirmedSkyHits':int(count)})
 print(k,'modeled hits into confirmed sky',int((I>=0).sum()),flush=True)
rows=[q for q in objects if len(q['views'])>=2 and sum(x['confirmedSkyHits'] for x in q['views'])>=30]
rows.sort(key=lambda q:sum(x['confirmedSkyHits'] for x in q['views']),reverse=True)
(d/'audit-806-private.json').write_text(json.dumps({'objects':objects,'repeatContradictions':rows,'confirmedSkyLineDisplayCoordinates':limits,'limits':'Manual conservative source sky polygons in three elevated training views; likely excessive modeled height or horizontal alignment errors, not proof of exact correct height. Need independent geometry checks and holdout renders before replacing.'},indent=2))
print('806 repeated contradictions',[(r['name'],r['views']) for r in rows[:20]],flush=True)
