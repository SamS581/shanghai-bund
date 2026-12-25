"""Reconstruct the two measured rail slopes and a recessed viewing terrace.
Keep the upper promenade and selected 560 rail geometry everywhere else.
Inferred lower deck/steps/sidewall are clearly identified; no new walk permission."""
import bpy,json,numpy as np,math
from mathutils import Vector,Matrix
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';m=json.load(open(p/'terrace-565-measurements-private.json'));E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);plane=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];n,s=m['profiles'];bottom=float(m['inferredLowerRailY']);railH=float(m['inferredRailHeightM'])
aN,bN=n['ySlope'],n['yIntercept'];aS,bS=s['ySlope'],s['yIntercept']
zN=(-.84-bN)/aN;zS=(-.84-bS)/aS;zNL=(bottom-bN)/aN;zSL=(bottom-bS)/aS
assert zS<zSL<zNL<zN
def gy(x,z):
 a,b,c=plane['planeYXZ'];y=a*x+b*z+c
 for q in plane['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
def inner(z):
 z=np.asarray(z);return np.where(z>-58.6,6.55+.36*np.clip((z+58.6)/(zN+58.6),0,1),6.55)
# Piecewise inferred lower landing and stepped surface. Outer top four hand
# matched nosings anchor the northern stair; remaining treads follow rail slope.
q=json.load(open(p/'stairs-profile-564/stair-nosing-measurements-private.json'));ts=np.array([r['P'][1:] for r in q['tracks'] if r['feature'] in ['T1','T2','T3','T4']])
# Both flights have an approximately .414m going. Use observed upper landing
# ground height, traced slope endpoint, and infer the lower common level.
pitch=q['medianGoingM'];northKnots=np.array([[zNL,bottom-railH],*sorted([[z,y] for y,z in ts]),[zN,gy(float(inner(zN)),zN)]])
southKnots=np.array([[zS,gy(float(inner(zS)),zS)],[zSL,bottom-railH]])
def continuous_floor(z):
 if z<zSL:return float(np.interp(z,southKnots[:,0],southKnots[:,1]))
 if z>zNL:return float(np.interp(z,northKnots[:,0],northKnots[:,1]))
 return bottom-railH
northZ=np.linspace(zNL,zN,math.ceil((zN-zNL)/pitch)+1);southZ=np.linspace(zS,zSL,math.ceil((zSL-zS)/pitch)+1)
breaks=np.r_[southZ,zNL,northZ[1:]];assert np.all(np.diff(breaks)>0)
heights=np.array([continuous_floor((u+v)/2) for u,v in zip(breaks[:-1],breaks[1:])]);heights[0]=gy(float(inner(zS)),zS);heights[-1]=gy(float(inner(zN)),zN)
def floor_at(z):return heights[np.clip(np.searchsorted(breaks,z,side='right')-1,0,len(heights)-1)]
cap=bpy.data.objects['solid continuous rail cap'];V=np.array([list(cap.matrix_world@v.co) for v in cap.data.vertices]);cz=-V[:,1];grid=np.arange(zS-2,zN+2,.08)
cx=[];cy=[]
for z in grid:
 i=np.argsort(abs(cz-z))[:8];cx.append(np.mean(V[i,0]));cy.append(np.max(V[i,2]))
from scipy.ndimage import gaussian_filter1d
cx=gaussian_filter1d(cx,2);cy=gaussian_filter1d(cy,2)
def weight(z):
 z=np.asarray(z);q=np.clip(np.minimum(z-zS,zN-z)/1.0,0,1);return q*q*(3-2*q)
def desiredX(z):return np.interp(z,[zS,zSL,zNL,zN],[s['meanRailX'],s['meanRailX'],n['meanRailX'],n['meanRailX']])
def desiredY(z):return np.maximum(bottom,np.minimum(-.84,np.maximum(aS*z+bS,aN*z+bN)))
def delta(z):
 w=weight(z);return (desiredX(z)-np.interp(z,grid,cx))*w,(desiredY(z)-np.interp(z,grid,cy))*w,w
def edge(z):
 dx,dy,w=delta(z);return float(np.interp(z,grid,cx)+dx+.39)
# Clip the rectangular/linearly tapered recess out of all upper paving
# meshes, retaining every material index and interpolated loop UV.
def clip(poly,F,side=True):
 if not poly:return []
 out=[]
 for a,b in zip(poly,poly[1:]+poly[:1]):
  da=F(a[0]);db=F(b[0]);ina=da>=-1e-7 if side else da<=1e-7;inb=db>=-1e-7 if side else db<=1e-7
  if ina:out.append(a)
  if ina!=inb:
   t=da/(da-db);out.append((a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t))
 return out if len(out)>=3 else []
def outside(poly,fs):
 out=[];q=poly
 for F in fs:
  if not q:break
  x=clip(q,F,False)
  if x:out.append(x)
  q=clip(q,F,True)
 return out
segments=[(zS,-58.6,0.,6.55),(-58.6,zN,.36/(zN+58.6),6.55+.36*58.6/(zN+58.6))]
def cut_obj(o,maxX):
 old=o.data;uvs=[u.name for u in old.uv_layers];world=np.asarray([list(o.matrix_world@v.co) for v in old.vertices]);inv=o.matrix_world.inverted();verts=[];faces=[];matids=[];loopUV=[];changed=0
 for f in old.polygons:
  poly=[]
  for k in f.loop_indices:
   v=world[old.loops[k].vertex_index];uv=np.array([list(old.uv_layers[u].data[k].uv) for u in uvs],dtype=float).reshape(-1,2);poly.append((v,uv))
  polys=[poly]
  for lo,hi,a,b in segments:
   constraints=[lambda v,l=lo:-v[1]-l,lambda v,h=hi:h+v[1],lambda v,a=a,b=b:v[0]-(a*(-v[1])+b)]
   if maxX is not None:constraints.append(lambda v,m=maxX:m-v[0])
   new=[]
   for q in polys:
    vv=np.asarray([x[0] for x in q]);
    # Skip disjoint face without generating repeated overlapping boundary.
    if vv[:,1].max()<-hi or vv[:,1].min()>-lo or vv[:,0].max()<6.54 or (maxX is not None and vv[:,0].min()>maxX):new.append(q);continue
    new+=outside(q,constraints)
   polys=new
  if len(polys)!=1 or len(polys[0])!=len(poly):changed+=1
  for q in polys:
   # Drop degenerate split faces.
   P=np.array([a[0] for a in q]);
   if sum(np.linalg.norm(np.cross(P[j]-P[0],P[j+1]-P[0])) for j in range(1,len(P)-1))<1e-8:continue
   ix=len(verts);verts.extend([list(inv@Vector(a[0])) for a in q]);faces.append(tuple(range(ix,ix+len(q))));matids.append(f.material_index);loopUV+= [a[1] for a in q]
 if not changed:return 0
 me=bpy.data.meshes.new(old.name+' 565 clipped recess');me.from_pydata(verts,[],faces);me.update()
 for mm in old.materials:me.materials.append(mm)
 for f,i in zip(me.polygons,matids):f.material_index=i
 for j,name in enumerate(uvs):
  u=me.uv_layers.new(name=name)
  for k,uv in enumerate(loopUV):u.data[k].uv=uv[j]
 o.data=me
 return changed
cuts={}
for o in list(bpy.data.objects):
 if o.type!='MESH':continue
 name=o.name
 if name.startswith('photographic paving band'):
  if name.endswith(('tile-02','tile-03')):cuts[name]=cut_obj(o,None)
 elif name in ['actual west land underlying existing promenade','actual west retaining shoreline under deck','continuous solid lower street context','mapped road west/east carriageways']:
  cuts[name]=cut_obj(o,16.)
# Shape existing continuous rail/curb/seawall over the inferred lower terrace.
# Existing cap remains continuous, exact global geometry unchanged outside.
counts={}
for o in bpy.data.objects:
 if o.type!='MESH':continue
 name=o.name
 kind='cap' if name=='solid continuous rail cap' else 'wire' if name.startswith('steel tension wire') else 'post' if name.startswith('leaning steel post') else 'curb' if name.startswith('continuous photo-guided stone river rail curb') else 'seawall' if name.startswith('continuous physical seawall') else None
 if not kind:continue
 v=np.asarray([list(o.matrix_world@x.co) for x in o.data.vertices]);zz=-v[:,1];mask=(zz>zS)&(zz<zN)
 if not mask.any():continue
 dx,dy,w=delta(zz[mask]);vv=v[mask];ycap=np.interp(zz[mask],grid,cy)
 if kind in ['post','wire']:
  # Terrace posts seen nearly vertical rather than the upper promenade lean.
  ff=np.clip((ycap-vv[:,2])/.9,0,1);vv[:,0]+=dx-.30*w*ff;vv[:,2]+=dy
 elif kind=='curb':vv[:,0]+=dx-.28*w;vv[:,2]+=dy
 elif kind=='seawall':
  vv[:,0]+=dx-.20*w;ff=np.clip((vv[:,2]+5.55)/3.7,0,1);vv[:,2]+=dy*ff
 else:vv[:,0]+=dx;vv[:,2]+=dy
 if o.data.users>1:o.data=o.data.copy()
 inv=o.matrix_world.inverted()
 for j,q0 in zip(np.flatnonzero(mask),vv):o.data.vertices[int(j)].co=inv@Vector(q0)
 o.data.update();counts[kind]=counts.get(kind,0)+int(mask.sum())
# Remove old inferred piers inside the lowered terrace, rather than leave them
# suspended. The measured end piers are reconstructed separately.
hidden=[]
for o in bpy.data.objects:
 if o.type=='MESH' and o.name.startswith(('inferred granite pier','inferred pier cap')):
  v=np.asarray([list(o.matrix_world@q.co) for q in o.data.vertices]);z=-v[:,1].mean()
  if zS<z<zN:o.hide_render=True;o.hide_viewport=True;hidden.append(o.name)
# New physically textured stone steps and risers, not a projected photo.
stone=bpy.data.materials['stone structure'];paving=bpy.data.materials['lower plaza paving PBR']
def mesh(name,quads,mats,ids):
 vv=[];ff=[]
 for face in quads:
  start=len(vv);vv+=face;ff.append(tuple(range(start,start+len(face))))
 me=bpy.data.meshes.new(name);me.from_pydata(vv,[],ff);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o)
 for ma in mats:me.materials.append(ma)
 u=me.uv_layers.new(name='UVMap')
 for f,idx in zip(me.polygons,ids):
  f.material_index=idx
  for li in f.loop_indices:
   x,y,z=me.vertices[me.loops[li].vertex_index].co
   if abs(f.normal.z)>.5:u.data[li].uv=(x,y)
   else:u.data[li].uv=(x+y,z)
 return o
Q=[];ids=[]
for i,(a,b) in enumerate(zip(breaks[:-1],breaks[1:])):
 # inner barrier far face + a tiny overlap, continuous outer seawall.
 h=heights[i];x0a=float(inner(a))+.20;x0b=float(inner(b))+.20;xa=edge(a);xb=edge(b)
 Q.append([(x0a,-a,h),(xa,-a,h),(xb,-b,h),(x0b,-b,h)]);ids.append(0)
 if i+1<len(heights):
  h1=heights[i+1];Q.append([(x0b,-b,h),(xb,-b,h),(xb,-b,h1),(x0b,-b,h1)]);ids.append(1)
mesh('565 physical recessed terrace steps and inferred lower landing',Q,[paving,stone],ids)
# Barrier retaining upper promenade, with stone coping at measured height.
Q=[];ids=[]
for a,b in zip(np.linspace(zS,zN,math.ceil((zN-zS)/.35)+1)[:-1],np.linspace(zS,zN,math.ceil((zN-zS)/.35)+1)[1:]):
 x0a=float(inner(a));x0b=float(inner(b));x1a=x0a+.25;x1b=x0b+.25
 ya=gy(x0a,a)+1.05;yb=gy(x0b,b)+1.05;ba=min(gy(x0a,a),floor_at(a))-.12;bb=min(gy(x0b,b),floor_at(b))-.12
 Q.extend([[(x0a,-a,ba),(x0a,-b,bb),(x0b,-b,yb),(x0a,-a,ya)],[(x1a,-a,ba),(x1b,-b,bb),(x1b,-b,yb),(x1a,-a,ya)],[(x0a,-a,ya),(x1a,-a,ya),(x1b,-b,yb),(x0b,-b,yb)]])
 ids += [0,0,0]
mesh('565 stone inner terrace retaining barrier',Q,[stone],ids)
def cube(name,x,z,y0,y1,dx,dz,ma):
 bpy.ops.mesh.primitive_cube_add(size=1,location=(x,-z,(y0+y1)/2));o=bpy.context.object;o.name=name;o.dimensions=(dx,dz,y1-y0);o.data.materials.append(ma);return o
for label,x,z in [('northern',11.18,-56.53),('southern',11.02,-92.43)]:
 h=gy(x,z);cube('565 '+label+' measured position stair pier',x,z,h-.08,h+1.02,.57,.54,stone);cube('565 '+label+' stair pier cap',x,z,h+1.02,h+1.10,.66,.64,stone)
# Preserve anonymous crowd placements on the main path. Lower only those
# existing instances physically located in the recessed area, hide those
# directly intersecting the new wall (not observed identities).
moved=0;occluded=0
for o in bpy.data.objects:
 if not o.name.startswith('crowd CC0') or not o.instance_collection:continue
 x,z=float(o.location.x),float(-o.location.y)
 if zS<z<zN:
  if abs(x-inner(z))<.38:o.hide_render=True;occluded+=1
  elif inner(z)+.38<x<edge(z)-.15:o.location.z+=floor_at(z)-gy(x,z);moved+=1
assert min(float(inner(z))-float(np.interp(z,E[:,0],E[:,1]+E[:,3])) for z in np.linspace(zS,zN,600))>.20
r={'cutObjects':cuts,'deformedRailVertices':counts,'removedInferredPierObjects':len(hidden),'stairTreads':len(heights)-1,'inferredTerraceLengthM':zN-zS,'mainEnvelopeChanged':False,'movedCrowdInstances':moved,'hiddenCrowdWallIntersections':occluded,'minimumConservativeBarrierGapM':min(float(inner(z))-float(np.interp(z,E[:,0],E[:,1]+E[:,3])) for z in np.linspace(zS,zN,600)),'limits':'Measured opposing rail slopes and upper tread anchors, inferred inner wall extent and lower landing; no terrace access certified. New physical geometry experimental pending actual independent renders.'}
(p/'terrace-565-scene-report.json').write_text(json.dumps(r,indent=2));print(r,flush=True);bpy.context.scene.render.use_persistent_data=False;bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-565-terrace-candidate.blend'))
