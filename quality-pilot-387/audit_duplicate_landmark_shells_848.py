"""Find generic OSM proxy faces hiding independently authored architecture.

For each frozen source building ray, intersect all visible west meshes and,
if it strikes a generic solid first, check the corresponding authored
landmark geometry for a second intersection. This is a diagnostic of
modeled occlusion, not a reconstruction of missing building geometry.
No photo color, held-out images, or actual user landmarks are read."""
import bpy,re,json,numpy as np
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
p=Path.cwd()/'quality-pilot-387';out=p/'duplicate-landmark-audit-848';out.mkdir(exist_ok=True)
d=p/'west-route-audit-836';A=np.load(d/'rays-836-private.npz');M=json.load(open(d/'rays-836-private.json'));ray=A['worldRays'];building=A['building']
class MeshGroup:
 def __init__(self):
  self.vertices=[];self.faces=[];self.faceIds=[]
 def add(self,o,idx):
  start=len(self.vertices);self.vertices.extend(o.matrix_world@v.co for v in o.data.vertices)
  self.faces.extend(tuple(start+k for k in f.vertices) for f in o.data.polygons);self.faceIds.extend([idx]*len(o.data.polygons))
 def tree(self):
  return BVHTree.FromPolygons(self.vertices,self.faces,all_triangles=False)
allgeo=MeshGroup();author={};generic={};meta=[]
for o in bpy.data.objects:
 if o.type!='MESH' or o.hide_render or bool(o.get('bund_replaced_by_physical',False)):continue
 match=re.match(r'^(solid building|landmark) (\d+)(?: |$)',o.name)
 if not match or len(o.data.vertices)<3:continue
 kind,id=match.groups();V=np.array([o.matrix_world@v.co for v in o.data.vertices],dtype='f4')
 if V[:,2].max()<6 or np.mean(V[:,0])>125:continue
 idx=len(meta);meta.append({'name':o.name,'kind':kind,'id':id,'lo':V.min(0).tolist(),'hi':V.max(0).tolist()});allgeo.add(o,idx)
 if kind=='landmark':author.setdefault(id,MeshGroup()).add(o,idx)
 else:generic[id]=idx
pairs=set(author)&set(generic);trees={id:author[id].tree() for id in pairs};tree=allgeo.tree();faceIds=np.array(allgeo.faceIds,dtype='i4')
def B(x):return Vector((float(x[0]),float(-x[2]),float(x[1])))
D=[B(x).normalized() for x in ray.reshape(-1,3)]
stats={id:{'genericFirst':0,'authoredFirst':0,'blockedAuthored':0,'blockedDepths':[],'blockedByStation':{},'genericFaces':{},'authoredHits':{},'genericExteriorHits':[]} for id in pairs}
for i,q in enumerate(M['stations']):
 C=B(q['C']);S=building[i].ravel();selected=np.flatnonzero(S)
 for k in selected:
  hit,normal,j,dist=tree.ray_cast(C,D[int(k)],1500.)
  if j is None:continue
  a=meta[faceIds[j]];id=a['id']
  if id not in pairs:continue
  t=stats[id]
  if a['kind']=='landmark':t['authoredFirst']+=1;continue
  t['genericFirst']+=1
  hit2,n2,j2,dist2=trees[id].ray_cast(C,D[int(k)],1500.)
  if j2 is None:continue
  gap=float(dist2-dist)
  # Issue occurs when same ID's generic fallback is measurably in front
  # of authored surface, not numerical z-fighting. Track plausible 0.15–8m.
  if gap<.15:continue
  t['blockedAuthored']+=1;t['blockedDepths'].append(gap);t['blockedByStation'][str(round(q['stationM'],3))]=1+t['blockedByStation'].get(str(round(q['stationM'],3)),0)
  t['genericFaces'][str(j)]=1+t['genericFaces'].get(str(j),0)
  t['authoredHits'][meta[author[id].faceIds[j2]]['name']]=1+t['authoredHits'].get(meta[author[id].faceIds[j2]]['name'],0)
  if len(t['genericExteriorHits'])<5000:t['genericExteriorHits'].append([float(v) for v in hit]+[float(v) for v in hit2])
 if i%5==0:print('848 stations',i+1,'/',len(M['stations']),flush=True)
summary=[];private=[]
for id,t in stats.items():
 B0=t.pop('blockedDepths');H=t.pop('genericExteriorHits');gf=t.pop('genericFaces');n=t['blockedAuthored'];blocked=float(n/max(t['genericFirst'],1));stats0={**t,'id':id,'genericObject':meta[generic[id]]['name'],'genericBoundsBlenderM':[meta[generic[id]]['lo'],meta[generic[id]]['hi']],'blockedFractionOfGenericFirst':blocked,'medianGapM':float(np.median(B0)) if B0 else None,'p90GapM':float(np.percentile(B0,90)) if B0 else None,'stationsWithOcclusion':len(t['blockedByStation']),'reasonableCandidate':bool(n>=80 and len(t['blockedByStation'])>=3 and np.median(B0)<8)}
 private.append({**stats0,'genericFaces':gf,'pairedHitCoordinatesBlenderM':H})
 summary.append({k:v for k,v in stats0.items() if k not in ('blockedByStation','authoredHits')})
summary.sort(key=lambda r:r['blockedAuthored'],reverse=True)
report={'trainingCameras':len(M['stations']),'activeGenericAuthoredPairs':len(pairs),'raysTested':int(building.sum()),'rows':summary,'limits':'Only geometric same-ID occlusion diagnostic, not source validation; generic fallback may legitimately be in front where authored geometry is approximate. Stage each correction conservatively and validate actual rendered eye and frozen source views.'}
(out/'audit-public.json').write_text(json.dumps(report,indent=2));(out/'audit-private.json').write_text(json.dumps(private,indent=2));print('848',json.dumps(report,indent=2),flush=True)
