"""Exact named pair solid walls on validated source-ground. No mall or new lighting."""
import bpy,bmesh,json,numpy as np
from pathlib import Path
P=Path.cwd()
def build():
 A=json.load((P/'named-raffles-integrated-replacement-native-audit-private.json').open());assert A['passPhysicalAndSourceDepth'] and A['verticalConflicts']==0
 D=json.load((P/'named-raffles-source-facades-private.json').open());F=json.load((P/'named-raffles-local-foundation-triangulated-private.json').open());T=json.load((P/'named-raffles-towers-frozen-private.json').open())
 assert '2004 named tower pair local foundation CP1331' in bpy.data.objects
 result=[]
 for side,ring in D['polys'].items():
  r=np.asarray(ring);n=len(r);base=np.asarray(A['actualBottomRingZ'][side]);assert len(base)==n and np.all(np.isfinite(base))
  faces={q['faceIndex']:q for q in D['faces'] if q['tower']==side and q['heldPass']};assert len(faces)==3
  top=T['towers'][side]['roofZ'];mid=top-100
  assert abs(top-(T['towers'][side]['baseZ']+263))<1e-8 and max(base)<mid
  V=np.concatenate([np.c_[r,base],np.c_[r,np.full(n,mid)],np.c_[r,np.full(n,top)]])
  polys=[list(reversed(range(n))),list(range(2*n,3*n))]
  for i in range(n):
   j=(i+1)%n;polys.append([i,j,n+j,n+i]);polys.append([n+i,n+j,2*n+j,2*n+i])
  name='2004 named Raffles City '+side+' CP1331';assert name not in bpy.data.objects
  mesh=bpy.data.meshes.new(name);mesh.from_pydata(V.tolist(),[],polys);mesh.update();assert not mesh.validate(verbose=False,clean_customdata=False)
  bm=bmesh.new();bm.from_mesh(mesh);assert all(e.is_manifold for e in bm.edges) and bm.calc_volume(signed=True)>0;volume=float(bm.calc_volume(signed=True));bm.free()
  ob=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(ob)
  rgb=np.median([q['flatRGB'] for q in faces.values()],axis=0);lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
  backing=bpy.data.materials.new(name+' inferred opaque surfaces');backing.use_nodes=True;bs=backing.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*(.75*lin),1.);bs.inputs['Roughness'].default_value=.9;mesh.materials.append(backing)
  uv=mesh.uv_layers.new(name='Source-supported upper-wall UV')
  for i,face in faces.items():
   index=3+2*i
   for l,t in zip(mesh.polygons[index].loop_indices,[(0,0),(1,0),(1,1),(0,1)]):uv.data[l].uv=t
   m=bpy.data.materials.new(name+' source-qualified wall '+str(i));m.use_nodes=True;N=m.node_tree.nodes;L=m.node_tree.links;N.clear();o=N.new('ShaderNodeOutputMaterial');u=N.new('ShaderNodeUVMap');u.uv_map=uv.name
   I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(P/face['texture']),check_existing=True);I.image.pack();I.extension='EXTEND';L.new(u.outputs['UV'],I.inputs['Vector'])
   K=N.new('ShaderNodeTexImage');K.image=bpy.data.images.load(str(P/face['mask']),check_existing=True);K.image.colorspace_settings.name='Non-Color';K.image.pack();K.extension='EXTEND';L.new(u.outputs['UV'],K.inputs['Vector'])
   E=N.new('ShaderNodeEmission');L.new(I.outputs['Color'],E.inputs[0]);Dif=N.new('ShaderNodeBsdfPrincipled');Dif.inputs['Roughness'].default_value=.9;Dif.inputs['Base Color'].default_value=(*(.75*lin),1.)
   LP=N.new('ShaderNodeLightPath');a=N.new('ShaderNodeMath');a.operation='MULTIPLY';L.new(LP.outputs['Is Camera Ray'],a.inputs[0]);L.new(K.outputs['Color'],a.inputs[1]);mix=N.new('ShaderNodeMixShader');L.new(a.outputs[0],mix.inputs[0]);L.new(Dif.outputs[0],mix.inputs[1]);L.new(E.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],o.inputs['Surface'])
   mesh.materials.append(m);mesh.polygons[index].material_index=len(mesh.materials)-1
  result.append(dict(tower=side,vertices=len(V),faces=len(polys),positiveVolumeM3=volume,baseZRange=list(map(float,[min(base),max(base)])),roofZ=top,sourceFaces=len(faces),strictTexels=sum(q['validTexels'] for q in faces.values())))
 bpy.context.view_layer.update()
 return dict(towers=result,limits='Exact public named map footprint and fixed official height above approximate ground. Physical manifold solids. Strict top-wall source masks camera-only; unseen backing and lower façades inferred non-emissive, no new physical light or podium.')
