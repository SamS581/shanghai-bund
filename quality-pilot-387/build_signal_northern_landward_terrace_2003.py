"""Extend the observed raised-lawn surface only on training-supported cells
contiguous with existing physical lawn. Match existing turf elevation, use
actual lower terrain for retaining support. No change to any walkable deck,
mapped road, river railing, or original meshes. Inferred lawn surface and
sidewall geometry, not surveyed depth."""
import bpy,numpy as np,json,sys,collections,math
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-lawn-landward-support-private.npz');s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();height=float(Q['height']);occ=Q['occupancy'] & (Q['cameraSupport']>=4);xz=Q['gridXZ'];sp=float(Q['spacing']);F,N=Q['F'],Q['N'];C=np.load(R/'northern-canopy-training-cameras-private.npz')['C'];route=C[44:62][:,[0,2]];a=route[:-1];d=route[1:]-a
def distance(p):
 t=np.clip(((p-a)*d).sum(1)/np.maximum((d*d).sum(1),1e-9),0,1);return float(np.min(np.linalg.norm(a+t[:,None]*d-p,axis=1)))
def cast(x,z):
 loc=Vector((x,-z,height+.9))
 for _ in range(25):
  h,l,n,i,o,M=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=9)
  if not h:break
  if o.type=='MESH' and 0<=i<len(o.data.polygons):
   j=o.data.polygons[i].material_index;m=o.data.materials[j] if j<len(o.data.materials)else None
   if m:
    if (m.name.startswith('1718 grass') or m.name.startswith('2001 source-informed vivid green turf') or m.name.startswith('2002 source-informed vivid green turf'))and n.z>.7 and abs(l.z-height)<.06:return 'existing',float(l.z),m.name
    if n.z>.70 and ('lower stone and city land' in m.name or '1656 inferred local pale plaza backing' in m.name) and l.z<height-1.5:return 'lower',float(l.z),m.name
    if n.z>.70 and ('promenade' in m.name.lower() or 'paving' in m.name.lower() or 'carriageway' in m.name.lower() or 'plaza' in m.name.lower()):return 'protected',float(l.z),m.name
  loc=l+Vector((0,0,-.025))
 return 'missing',None,None
status={};low={};exist=set()
for i,j in zip(*np.where(occ)):
 p=xz[i,j]
 if distance(p)<6.8:continue
 typ,h,mat=cast(*p)
 status[(int(i),int(j))]=(typ,h,mat)
 if typ=='existing':exist.add((int(i),int(j)))
 if typ=='lower':low[int(i),int(j)]=h
# Only connected missing lower cells that touch actual lawn (one-cell adjacency).
adj=lambda ij:[(ij[0]+di,ij[1]+dj)for di,dj in ((1,0),(-1,0),(0,1),(0,-1))]
front=[k for k in low if any(y in exist for y in adj(k))];selected=set(front);queue=collections.deque(front)
while queue:
 k=queue.popleft()
 for z in adj(k):
  if z in low and z not in selected:selected.add(z);queue.append(z)
assert len(selected)>30,(len(low),len(selected),len(exist))
# geometry top slightly above old turf; side walls only at exposed edges
V=[];faces=[];matids=[];vertices={}
def vertex(p):
 k=tuple(np.round(p,5))
 if k not in vertices:vertices[k]=len(V);V.append(tuple(p))
 return vertices[k]
def pos(i,j,di,dj,h):
 pp=xz[i,j]+(di*F+dj*N)*sp*.5;return np.array((pp[0],-pp[1],h))
def quad(p,mi):faces.append(tuple(vertex(a)for a in p));matids.append(mi)
for i,j in sorted(selected):
 h=height+.012;pp=[pos(i,j,-1,-1,h),pos(i,j,1,-1,h),pos(i,j,1,1,h),pos(i,j,-1,1,h)]
 # orientation top must face up
 if np.cross(pp[1]-pp[0],pp[2]-pp[0])[2]<0:pp=pp[::-1]
 quad(pp,0)
 # Four faces only for exposed supported outside edge. Shared edges never duplicate.
 for neighbor,edge in [((i,j-1),((-1,-1),(1,-1))),((i+1,j),((1,-1),(1,1))),((i,j+1),((1,1),(-1,1))),((i-1,j),((-1,1),(-1,-1)))]:
  if neighbor in selected or neighbor in exist:continue
  q,r=edge;bottom=low[i,j]+.015
  quad([pos(i,j,*q,h),pos(i,j,*r,h),pos(i,j,*r,bottom),pos(i,j,*q,bottom)],1)
mesh=bpy.data.meshes.new('2003 corroborated terrace over inferred lower plaza backing');mesh.from_pydata(V,[],faces);mesh.update()
o=bpy.data.objects.new('2003 source-confirmed raised terrace continuation',mesh);s.collection.objects.link(o)
m=bpy.data.materials.new('2003 source-informed vivid green turf physical albedo');m.use_nodes=True;nt=m.node_tree;n=nt.nodes.get('Principled BSDF');n.inputs['Base Color'].default_value=(.060,.20,.006,1);n.inputs['Roughness'].default_value=.83
tex=nt.nodes.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=75;tex.inputs['Detail'].default_value=3.5;coord=nt.nodes.new('ShaderNodeTexCoord');nt.links.new(coord.outputs['Object'],tex.inputs['Vector']);ramp=nt.nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.18;ramp.color_ramp.elements[0].color=(.026,.11,.003,1);ramp.color_ramp.elements[1].position=.83;ramp.color_ramp.elements[1].color=(.097,.26,.014,1);nt.links.new(tex.outputs['Fac'],ramp.inputs['Fac']);nt.links.new(ramp.outputs['Color'],n.inputs['Base Color']);bump=nt.nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.28;bump.inputs['Distance'].default_value=.016;nt.links.new(tex.outputs['Fac'],bump.inputs['Height']);nt.links.new(bump.outputs['Normal'],n.inputs['Normal'])
mesh.materials.append(m);mesh.materials.append(bpy.data.materials['1718 inferred warm-neutral bounded retaining support']);mesh.polygons.foreach_set('material_index',np.array(matids,np.int32))
import bmesh
bm=bmesh.new();bm.from_mesh(mesh);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(mesh);bm.free();mesh.update()
# Ground support and upper surface extent explicitly estimated. Preserve all preexisting geometry.
mode=sys.argv[-1];report={'limits':'Current lawn elevation and at least three distinct photo support, including at least two direct landward votes; actual lower terrain used for sidewall support; only cells connected to existing lawn. Inferred platform/retaining surfaces, no surveyed exact structure, no walkway or original mesh changes.','sourceCells':int(occ.sum()),'existingGrassCells':len(exist),'lowerTerrainCells':len(low),'selectedConnectedExtensionCells':len(selected),'areaM2':len(selected)*sp**2,'minimumRouteDistanceM':min(distance(xz[k])for k in selected),'vertices':len(V),'faces':len(faces),'topFaces':len(selected),'retainingFaces':int(sum(matids)),'physicalElevationAboveSupportMedianM':float(np.median([height-low[k]for k in selected]))}
(R/f'northern-landward-terrace-{mode}-public.json').write_text(json.dumps(report,indent=2));np.savez_compressed(R/f'northern-landward-terrace-{mode}-private.npz',points=np.array([[*xz[k],height]for k in sorted(selected)]),gridIndices=np.array(sorted(selected)));print(report,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-landward-terrace-2003-trial.blend'),compress=False)
