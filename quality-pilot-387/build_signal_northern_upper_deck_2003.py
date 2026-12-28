"""Trial a physically connected missing upper-promenade surface immediately
in front of the source-measured far stair guard. Require independent
source pavement mask votes, current upper deck continuity, and actual lower
terrain support. Preserve known staircase surfaces, guards and navigation."""
import bpy,numpy as np,json,collections,sys
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-landward-upper-deck-source-support-private.npz');F,N=Q['F'],Q['N'];xz=Q['gridXZ'];groundY=Q['ground'];sp=float(Q['spacing']);occ=Q['occupancy'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get()
E=set();L={};status=collections.Counter()
def cast(p,h):
 x,z=p;loc=Vector((x,-z,h+.7))
 for j in range(30):
  hit,l,n,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=10)
  if not hit:break
  if o.type=='MESH'and n.z>.65 and 0<=i<len(o.data.polygons):
   mi=o.data.polygons[i].material_index;m=o.data.materials[mi]if mi<len(o.data.materials)else None
   if m:
    name=o.name.lower();mn=m.name.lower()
    if 'stair' in name or 'stair' in mn:return 'protectedStair',float(l.z)
    if any(k in name for k in ('lawn','shrub','grass','terrace')) or 'grass' in mn or 'turf' in mn:return 'protectedLawn',float(l.z)
    if abs(l.z-h)<.40 and any(k in name for k in ('deck','upper path','promenade','paving','plaza','walk','ground','stone')) and not any(k in name for k in ('rail','guard','visitor','tree','leaf','cart','bench')):return 'upper',float(l.z)
    if l.z<h-1.35 and ('lower stone and city land' in mn or 'inferred local pale plaza backing' in mn or 'mapped footway stone backing' in mn):return 'lower',float(l.z)
    if 'carriageway' in mn or 'river' in mn:return 'protected',float(l.z)
  loc=l+Vector((0,0,-.025))
 return 'missing',None
for i,j in zip(*np.where(occ)):
 typ,h=cast(xz[i,j],groundY[i,j]);status[typ]+=1
 if typ=='upper':E.add((int(i),int(j)))
 if typ=='lower' and Q['sourceSupport'][i,j]>=2:L[int(i),int(j)]=h
adj=lambda ij:[(ij[0]+i,ij[1]+j)for i,j in ((1,0),(-1,0),(0,1),(0,-1))]
front=[k for k in L if any(p in E for p in adj(k))];sel=set(front);q=collections.deque(front)
while q:
 k=q.popleft()
 for p in adj(k):
  if p in L and p not in sel:sel.add(p);q.append(p)
assert len(sel)>10,(len(sel),len(L),len(E),dict(status))
V=[];faces=[];mi=[];lookup={}
def vert(p):
 k=tuple(np.round(p,5))
 if k not in lookup:lookup[k]=len(V);V.append(tuple(p))
 return lookup[k]
def p(i,j,di,dj,h):
 q=xz[i,j]+(di*F+dj*N)*sp*.5;return np.array([q[0],-q[1],h])
def quad(q,m):faces.append(tuple(vert(v)for v in q));mi.append(m)
# Ground plane only slopes along longitudinal coordinate: corners consistent.
slope=float((groundY[-1,0]-groundY[0,0])/(Q['tt'][-1]-Q['tt'][0]))
def top(i,j,di,dj):return float(groundY[i,j]+slope*di*sp*.5+.010)
for i,j in sorted(sel):
 q=[p(i,j,di,dj,top(i,j,di,dj))for di,dj in ((-1,-1),(1,-1),(1,1),(-1,1))]
 if np.cross(q[1]-q[0],q[2]-q[0])[2]<0:q=q[::-1]
 quad(q,0)
 for neighbor,edge in [((i,j-1),((-1,-1),(1,-1))),((i+1,j),((1,-1),(1,1))),((i,j+1),((1,1),(-1,1))),((i-1,j),((-1,1),(-1,-1)))]:
  if neighbor in sel or neighbor in E:continue
  a,b=edge;z=L[i,j]+.015;quad([p(i,j,*a,top(i,j,*a)),p(i,j,*b,top(i,j,*b)),p(i,j,*b,z),p(i,j,*a,z)],1)
m=bpy.data.meshes.new('2003 source-measured upper promenade physical patch');m.from_pydata(V,[],faces);m.update();o=bpy.data.objects.new('2003 source-supported raised upper promenade extension',m);s.collection.objects.link(o)
# Realistic physically shaded grey stone with subtle joints. Native material
# reuse only where its texture coordinates are object independent; explicit
# planar node coordinates aligned to the actual source route.
mat=bpy.data.materials.new('2003 source-informed upper deck granite slabs');mat.use_nodes=True;nt=mat.node_tree;bs=nt.nodes.get('Principled BSDF');bs.inputs['Roughness'].default_value=.82
geom=nt.nodes.new('ShaderNodeNewGeometry');sep=nt.nodes.new('ShaderNodeSeparateXYZ');nt.links.new(geom.outputs['Position'],sep.inputs['Vector'])
# Use object-independent world x/y in stone joint texture: physical grid
# spacing approximately .60 x 1.20 m. Existing upper surface kept unchanged.
brick=nt.nodes.new('ShaderNodeTexBrick');brick.inputs['Scale'].default_value=1.;brick.inputs['Brick Width'].default_value=1.20;brick.inputs['Row Height'].default_value=.60;brick.inputs['Mortar Size'].default_value=.006;brick.inputs['Mortar Smooth'].default_value=.002;brick.inputs['Color1'].default_value=(.26,.27,.28,1);brick.inputs['Color2'].default_value=(.20,.22,.24,1);brick.inputs['Mortar'].default_value=(.095,.10,.105,1);vec=nt.nodes.new('ShaderNodeCombineXYZ');dotF=nt.nodes.new('ShaderNodeVectorMath');dotF.operation='DOT_PRODUCT';dotF.inputs[1].default_value=(float(F[0]),-float(F[1]),0.);dotN=nt.nodes.new('ShaderNodeVectorMath');dotN.operation='DOT_PRODUCT';dotN.inputs[1].default_value=(float(N[0]),-float(N[1]),0.);nt.links.new(geom.outputs['Position'],dotF.inputs[0]);nt.links.new(geom.outputs['Position'],dotN.inputs[0]);nt.links.new(dotF.outputs['Value'],vec.inputs['X']);nt.links.new(dotN.outputs['Value'],vec.inputs['Y']);nt.links.new(vec.outputs[0],brick.inputs['Vector']);nt.links.new(brick.outputs['Color'],bs.inputs['Base Color']);bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.25;bump.inputs['Distance'].default_value=.008;bump.invert=True;nt.links.new(brick.outputs['Fac'],bump.inputs['Height']);nt.links.new(bump.outputs['Normal'],bs.inputs['Normal'])
m.materials.append(mat);m.materials.append(bpy.data.materials['1718 inferred warm-neutral bounded retaining support']);m.polygons.foreach_set('material_index',np.array(mi,np.int32))
mode=sys.argv[-1];rep={'limits':'2+ distinct source gray paving votes within actual measured guard base boundary; only missing lower terrain cells connected to current upper deck. No actual stair, river guard or route changes. Inferred new stone and structural supports.','sourceCells':int(occ.sum()),'actualCellTypes':dict(status),'selectedCells':len(sel),'extensionAreaM2':len(sel)*sp**2,'supportHeightGapMedianM':float(np.median([groundY[k]-L[k]for k in sel])),'vertices':len(V),'faces':len(faces)}
(R/f'northern-upper-deck-extension-{mode}-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-upper-deck-extension-2003-trial.blend'),compress=False)
