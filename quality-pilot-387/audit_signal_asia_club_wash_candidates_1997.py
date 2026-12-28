"""Search plausible local scenic light mounting/aim positions at observed
front wall planes. Every proposed beam is ray-tested against current scene.
Do not publish coordinates or claim installed fixture locations."""
from pathlib import Path
import bpy,json,numpy as np,collections
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();data=json.loads((R/'asia-club-wall-planes-private.json').read_text());G=collections.defaultdict(list)
for p in data:
 if p['visibleFacing']>=.55:G[p['material']].append(p)
chosen=[];pub={}
for j,(mat,faces) in enumerate(G.items()):
 V=np.concatenate([p['verticesXYZ']for p in faces]);n=np.array(faces[0]['outwardToCamera']);n/=np.linalg.norm(n);t=np.cross(np.array([0.,0.,1.]),n);t/=np.linalg.norm(t);nc=V.mean(0)@n;low,high=np.min(V@t),np.max(V@t);bottom,top=V[:,2].min(),V[:,2].max();span=high-low;H=top-bottom;count=max(4,round(span/6.0))
 hits=collections.Counter();valid=[]
 for k,u in enumerate(np.linspace(low+span*.075,high-span*.075,count)):
  wall=n*nc+t*u
  anyCandidate=[]
  for level,heightFraction in [('upper',.68),('mid',.40)]:
   for offset in [.65,1.2,2.0,3.0,4.5,6.0]:
    for mount in [1.0,H*.15,H*.27]:
     if mount>=H*heightFraction-1:continue
     loc=Vector(wall+n*offset+np.array([0,0,bottom+mount]));target=Vector(wall-n*.3+np.array([0,0,bottom+H*heightFraction]));direction=target-loc;dist=direction.length
     h,l,no,ix,o,ma=s.ray_cast(deps,loc,direction.normalized(),distance=dist+1.5)
     name=o.name if h else 'MISS';hits[name]+=1
     if not h or not o.name.startswith('1651 Asia and Club licensed reference geometry'):continue
     ratio=(l-loc).length/max(dist,1e-6)
     # A beam that hits the mounting wall immediately is useless; the target
     # must reach the intended upper/mid-height stone, not skim a near cap.
     if ratio<.72 or abs(l.z-target.z)>H*.14:continue
     score=abs(offset-1.8)*.35+abs(mount-(H*.18 if level=='upper'else H*.1))*.10+abs(l.z-target.z)*.15
     anyCandidate.append((score,{'wall':j,'station':k,'level':level,'loc':list(loc),'target':list(target),'rayHitDistanceM':float((l-loc).length),'offsetM':offset,'heightM':mount,'aimFraction':heightFraction}))
   cand=[x for x in anyCandidate if x[1]['level']==level]
   if cand:valid.append(min(cand,key=lambda x:x[0])[1])
 pub[str(j)]={'testedRays':sum(hits.values()),'validStations':len({r['station']for r in valid}),'validBeams':len(valid),'hitClasses':dict(hits.most_common(10))}
 chosen.extend(valid);print(j,pub[str(j)],flush=True)
(R/'asia-club-wash-candidates-private.json').write_text(json.dumps(chosen,indent=2));(R/'asia-club-wash-candidates-public.json').write_text(json.dumps({'limits':'Scenic ray-confirmed trial mount/aim candidates at inferred facade planes. Not surveyed, no exact installed luminaire claim.','wallGroups':pub,'qualifiedBeams':len(chosen)},indent=2))
