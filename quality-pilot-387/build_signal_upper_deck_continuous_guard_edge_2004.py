"""Complete small bounded gaps in the source-constrained landward upper
deck immediately before the measured real stair guard. The rail line and
visible photographs establish a continuous physical terrace; only bounded
near-support cells inside that measured span are inferred. No real stair or
river guard removal, no route modification."""
import bpy,numpy as np,json,collections,sys
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-landward-upper-deck-source-support-private.npz');D=json.loads((R/'northern-landward-stair-rail-fit-private.json').read_text());F,N,base=Q['F'],Q['N'],Q['base'];rt,lt=D['baseRight'],D['baseLeft'];sp=.16;tt=np.arange(rt['along']+.02,lt['along']-.02,sp);nn=np.arange(6.0,max(rt['cross'],lt['cross'])+.04,sp);t,n=np.meshgrid(tt,nn,indexing='ij');XZ=base+t[...,None]*F+n[...,None]*N;groundY=np.interp(t,[rt['along'],lt['along']],[rt['height'],lt['height']]);nrail=np.interp(t,[rt['along'],lt['along']],[rt['cross'],lt['cross']]);P=Q['points'][:,[0,2]];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();E=set();L={}
def cast(p,h):
 x,z=p;loc=Vector((x,-z,h+.7))
 for _ in range(30):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
  if not hit:break
  if o.type=='MESH'and n.z>.65 and 0<=i<len(o.data.polygons):
   mi=o.data.polygons[i].material_index;m=o.data.materials[mi]if mi<len(o.data.materials)else None
   if m:
    name=o.name.lower();mn=m.name.lower()
    if 'stair' in name or 'stair' in mn:return 'protected',float(l.z)
    if any(k in name for k in ('grass','lawn','shrub'))or 'grass'in mn or 'turf'in mn:return 'protected',float(l.z)
    if abs(l.z-h)<.35 and any(k in name for k in ('upper path','upper promenade','paving','deck','walk','stone')):return 'upper',float(l.z)
    if l.z<h-1.35 and any(k in mn for k in ('inferred local pale plaza backing','lower stone and city land','mapped footway stone backing')):return 'lower',float(l.z)
  loc=l+Vector((0,0,-.025))
 return 'none',None
for i in range(t.shape[0]):
 for j in range(t.shape[1]):
  if n[i,j]>nrail[i,j]+.02:continue
  p=XZ[i,j];near=float(np.min(np.linalg.norm(P-p,axis=1)));edgedist=nrail[i,j]-n[i,j]
  # Source-confirmed actual guard edge justifies narrow missing stone under
  # the real barrier. Else require proximity to sampled source pavement.
  if near>.65 and edgedist>.35:continue
  typ,h=cast(p,groundY[i,j])
  if typ=='upper':E.add((i,j))
  if typ=='lower':L[i,j]=h
adj=lambda k:[(k[0]+i,k[1]+j)for i,j in ((1,0),(-1,0),(0,1),(0,-1))]
front=[k for k in L if any(v in E for v in adj(k))];sel=set(front);q=collections.deque(front)
while q:
 k=q.popleft()
 for v in adj(k):
  if v in L and v not in sel:sel.add(v);q.append(v)
assert len(sel)>5,(len(sel),len(L),len(E))
V=[];faces=[];mi=[];lookup={}
def vert(p):
 k=tuple(np.round(p,5))
 if k not in lookup:lookup[k]=len(V);V.append(tuple(p))
 return lookup[k]
def point(i,j,di,dj,h):
 p=XZ[i,j]+(di*F+dj*N)*sp*.5;return np.array([p[0],-p[1],h])
slope=(lt['height']-rt['height'])/(lt['along']-rt['along'])
def top(i,j,di):return float(groundY[i,j]+slope*di*sp*.5+.012)
def quad(p,m):faces.append(tuple(vert(v)for v in p));mi.append(m)
for i,j in sorted(sel):
 p=[point(i,j,di,dj,top(i,j,di))for di,dj in ((-1,-1),(1,-1),(1,1),(-1,1))]
 if np.cross(p[1]-p[0],p[2]-p[0])[2]<0:p=p[::-1]
 quad(p,0)
 for neighbor,edge in [((i,j-1),((-1,-1),(1,-1))),((i+1,j),((1,-1),(1,1))),((i,j+1),((1,1),(-1,1))),((i-1,j),((-1,1),(-1,-1)))]:
  if neighbor in sel or neighbor in E:continue
  a,b=edge;z=L[i,j]+.015;quad([point(i,j,*a,top(i,j,a[0])),point(i,j,*b,top(i,j,b[0])),point(i,j,*b,z),point(i,j,*a,z)],1)
m=bpy.data.meshes.new('2004 physically supported continuous measured stair guard edge');m.from_pydata(V,[],faces);m.update();o=bpy.data.objects.new('2004 source-anchored bounded upper guard edge infill',m);s.collection.objects.link(o);m.materials.append(bpy.data.materials['2003 source-informed upper deck granite slabs']);m.materials.append(bpy.data.materials['1718 inferred warm-neutral bounded retaining support']);m.polygons.foreach_set('material_index',np.array(mi,np.int32));mode=sys.argv[-1];rep={'limits':'Actual source measured guard base, proximity to source pavement, actual connected upper and lower ground. Inferred bounded small gaps, not surveyed exact hidden construction. No existing stair/river guards or route removal.','connectedInfillCells':len(sel),'infillAreaM2':len(sel)*sp**2,'vertices':len(V),'faces':len(faces)}
(R/f'northern-upper-deck-continuous-edge-{mode}-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-upper-deck-continuous-edge-2004-trial.blend'),compress=False)
