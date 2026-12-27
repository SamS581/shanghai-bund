"""Audit candidate physical curb extension based on training-inferred line.
No geometry edits, no collision changes. Ground-only BVH avoids road traffic
occluding current actual material transition; separate scene rays mark occupied.
"""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
from mathutils.bvhtree import BVHTree
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';f=np.load(O/'lower-plaza-curb-fit-private.npz');p=f['ends'];normal=f['normal'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();vertices=[];faces=[];labels=[]
def matkind(m):
 if not m:return 0
 if any(v in m for v in ['inferred local pale plaza backing','source-informed pale plaza apron','lower stone and city land','1990 lower plaza scanned and observed dusk hybrid']):return 1
 if any(v in m for v in ['mapped carriageway micro-asphalt','physically worn white road marking']):return 2
 return 0
# Exact evaluated terrain triangles only; no low-level source images.
for o in s.objects:
 if o.type!='MESH' or o.hide_render:continue
 tags=[matkind(m.name if m else None) for m in o.data.materials]
 if not any(tags):continue
 e=o.evaluated_get(deps);me=e.data;me.calc_loop_triangles();base=len(vertices);vertices.extend([e.matrix_world@v.co for v in me.vertices])
 for tri in me.loop_triangles:
  k=tags[tri.material_index] if tri.material_index<len(tags)else 0
  if k:faces.append(tuple(base+i for i in tri.vertices));labels.append(k)
assert faces;tree=BVHTree.FromPolygons(vertices,faces,all_triangles=True);labels=np.array(labels)
def w(v):return Vector((v[0],-v[2],v[1]))
span=np.linalg.norm(p[1]-p[0]);step=.20;transitionM=4.5;tt=np.arange(-transitionM,span+transitionM+.001,step)/span;off=np.arange(-12,.201,step);xyz=[];kind=[];elev=[];occupied=[]
for t in tt:
 for d in off:
  a=p[0]*(1-t)+p[1]*t+normal*d;start=w([a[0],-1.5,a[2]]);v=Vector((0,0,-1));loc,no,ix,dist=tree.ray_cast(start,v,9)
  if loc is None or no.z<.75:k=0;y=np.nan;occ=False
  else:
   k=int(labels[ix]);y=float(loc.z);hit,l,n,idx,o,ma=s.ray_cast(deps,start,v,distance=max(.01,dist-.06));occ=bool(hit)
  xyz.append([a[0],a[2]]);kind.append(k);elev.append(y);occupied.append(occ)
kind=np.array(kind).reshape(len(tt),len(off));elev=np.array(elev).reshape(kind.shape);occ=np.array(occupied).reshape(kind.shape);xyz=np.array(xyz).reshape((*kind.shape,2))
# Candidate contiguous current road strip on the inferred plaza side (offset<0).
# Require stone to be found landward, exclude occupied parts and mark gaps.
candidate=np.zeros(kind.shape,bool);overlap=np.zeros(kind.shape,bool);trans=[];desired=np.full(len(tt),np.nan)
for i,k in enumerate(kind):
 border=np.where((k[:-1]==1)&(k[1:]==2))[0]
 if len(border):
  j=border[-1];old=float(.5*(off[j]+off[j+1]));trans.append(old)
  # Explicitly inferred short terminal blends, keep training line central.
  t=tt[i]*span
  w=1. if 0<=t<=span else np.clip((t+transitionM)/transitionM,0,1) if t<0 else np.clip((span+transitionM-t)/transitionM,0,1)
  w=w*w*(3-2*w);target=old*(1-w);desired[i]=target
  candidate[i,j+1:]=(k[j+1:]==2)&(off[j+1:]<=target)
  if candidate[i].any():overlap[i,:j+1]=(k[:j+1]==1)&(off[:j+1]>=old-.60)
np.savez_compressed(O/'lower-plaza-curb-taper-audit-private.npz',xz=xyz,kind=kind,groundY=elev,occupied=occ,candidate=candidate,overlap=overlap,desiredOffsets=desired,along=tt,offsets=off)
rep={'limits':'Model-only geometry and occupancy audit relative to inferred training line; no curb correction selected yet.','lengthM':span,'inferredTerminalBlendEachM':transitionM,'overlapAreaM2':float(overlap.sum()*step**2),'sampleSpacingM':step,'groundCrossSections':len(tt),'directGroundOnlyBorders':len(trans),'medianBorderOffsetM':float(np.median(trans)) if trans else None,'proposedStripAreaM2':float(candidate.sum()*step**2),'occupiedProposedAreaM2':float((candidate&occ).sum()*step**2),'unoccupiedProposedAreaM2':float((candidate&~occ).sum()*step**2)}
(O/'lower-plaza-curb-taper-audit-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
