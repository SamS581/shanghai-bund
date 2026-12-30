"""Reversible one mapped volume only after exact physical/local-ground gate."""
import bpy,bmesh,json,numpy as np
from pathlib import Path
P=Path.cwd()
def build():
 A=json.load((P/'mapped-building-local-native-audit-private.json').open());assert A['passPhysicalAndSourceDepth'] and A['verticalConflicts']==0
 D=json.load((P/'mapped-roof-source-facades-private.json').open());F=json.load((P/'mapped-building-local-foundation-private.json').open())
 r=np.asarray(D['ring']);n=len(r);base=np.asarray(A['actualBottomRingZ']);assert len(base)==n and np.all(np.isfinite(base))
 face=next(f for f in D['faces'] if f['heldPass']);ind=face['faceIndex'];mid,top=face['zRangeM'];assert abs(top-D['roofZ'])<1e-6 and np.max(base)<mid
 assert '2004 mapped roof local source foundation CP1324' in bpy.data.objects
 V=np.concatenate([np.c_[r,base],np.c_[r,np.full(n,mid)],np.c_[r,np.full(n,top)]])
 polys=[list(reversed(range(n))),list(range(2*n,3*n))]
 faces=[]
 for i in range(n):
  j=(i+1)%n;polys.append([i,j,n+j,n+i]);polys.append([n+i,n+j,2*n+j,2*n+i]);faces.append(len(polys)-1)
 name='2004 source-fit one mapped skyline building CP1325';assert name not in bpy.data.objects
 mesh=bpy.data.meshes.new(name);mesh.from_pydata(V.tolist(),[],polys);mesh.update();assert not mesh.validate(verbose=False,clean_customdata=False)
 bm=bmesh.new();bm.from_mesh(mesh);assert all(e.is_manifold for e in bm.edges) and bm.calc_volume(signed=True)>0;volume=float(bm.calc_volume(signed=True));bm.free()
 ob=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(ob)
 # No invented hidden architectural features: source median rough diffuse material.
 rgb=np.asarray(face['sourceMedianRGB']);lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
 mat=bpy.data.materials.new(name+' inferred opaque backing');mat.use_nodes=True;p=mat.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*(.75*lin),1.);p.inputs['Roughness'].default_value=.9;mesh.materials.append(mat)
 # One upper wall has separately source-qualified photographic appearance.
 # Encoded source is camera-only, not claimed PBR albedo, no physical emitter.
 uv=mesh.uv_layers.new(name='Mapped source upper wall coordinates');index=faces[ind]
 for l,t in zip(mesh.polygons[index].loop_indices,[(0,0),(1,0),(1,1),(0,1)]):uv.data[l].uv=t
 m=bpy.data.materials.new(name+' source-qualified upper wall');m.use_nodes=True;N=m.node_tree.nodes;L=m.node_tree.links;N.clear()
 o=N.new('ShaderNodeOutputMaterial');T=N.new('ShaderNodeUVMap');T.uv_map=uv.name
 I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(P/face['texture']),check_existing=True);I.image.pack();I.extension='EXTEND'
 E=N.new('ShaderNodeEmission');L.new(I.outputs['Color'],E.inputs[0]);DIF=N.new('ShaderNodeBsdfPrincipled');DIF.inputs['Roughness'].default_value=.88;L.new(I.outputs['Color'],DIF.inputs['Base Color']);LP=N.new('ShaderNodeLightPath');mix=N.new('ShaderNodeMixShader');L.new(LP.outputs['Is Camera Ray'],mix.inputs[0]);L.new(DIF.outputs[0],mix.inputs[1]);L.new(E.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],o.inputs['Surface']);mesh.materials.append(m);mesh.polygons[index].material_index=1
 bpy.context.view_layer.update()
 return dict(sourceFootprintAreaM2=F['report']['footprintAreaM2'],roofZ=top,actualBottomZRange=[float(base.min()),float(base.max())],vertices=len(V),faces=len(polys),positiveVolumeM3=volume,sourceWallFaceIndex=ind,strictSourceTexels=face['strictCorroboratedTexels'],sourceColorMixedHeldGate=True,limits='Actual mapped footprint, source-fit roof, native grounded base. One source-qualified upper face uses camera-only baked appearance, other walls/roof/lower details inferred rough physical backing. No new lighting or other scene changes.')
