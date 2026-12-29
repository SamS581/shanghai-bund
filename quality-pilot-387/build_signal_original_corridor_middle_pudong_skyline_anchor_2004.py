"""Bounded inferred skyline facade surfaces from calibrated source depth tracks.
Transparent outside source-supported colors; prior modeled city untouched.
Optional small surface offset is a render z-fighting hypothesis only."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(offset=0.):
 assert 0.<=offset<=1.5;D=json.load(open(R/'original-corridor-middle-pudong-skyline-anchor-prep-private.json'));V=np.array(D['vertices']);assert D['qualifiedTriangles']>50 and D['corroboratedTexels']>5000
 if offset:
  C=json.load(open(R/'original-corridor-middle-pudong-train-cameras-private.json'));q=next(v for v in C if v['row']==83);B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);p=B@np.asarray(q['cameraLocalM']);d=p-V;d/=np.linalg.norm(d,axis=1,keepdims=True).clip(1e-8);V+=d*offset
 m=bpy.data.meshes.new('2004 middle inferred source-depth grid Pudong skyline');m.from_pydata(V.tolist(),[],D['faces']);m.update();o=bpy.data.objects.new('2004 middle bounded Pudong source depth grid candidate',m);bpy.context.collection.objects.link(o);uv=m.uv_layers.new(name='Source relief UV');A=np.asarray(D['uv'],np.float32);uv.data.foreach_set('uv',A[[l.vertex_index for l in m.loops]].ravel())
 mat=bpy.data.materials.new('2004 middle bounded Pudong source supported dusk surface');mat.use_nodes=True;N,L=mat.node_tree.nodes,mat.node_tree.links;N.clear();O=N.new('ShaderNodeOutputMaterial');T=N.new('ShaderNodeUVMap');T.uv_map=uv.name
 I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(R/'original-corridor-middle-pudong-skyline-anchor-atlas-private.jpg'),check_existing=True);I.image.pack();I.extension='CLIP';L.new(T.outputs[0],I.inputs[0]);K=N.new('ShaderNodeTexImage');K.image=bpy.data.images.load(str(R/'original-corridor-middle-pudong-skyline-anchor-mask-private.png'),check_existing=True);K.image.colorspace_settings.name='Non-Color';K.image.pack();K.extension='CLIP';L.new(T.outputs[0],K.inputs[0]);E=N.new('ShaderNodeEmission');E.inputs['Strength'].default_value=1.;L.new(I.outputs['Color'],E.inputs[0]);tr=N.new('ShaderNodeBsdfTransparent');mix=N.new('ShaderNodeMixShader');L.new(K.outputs['Color'],mix.inputs[0]);L.new(tr.outputs[0],mix.inputs[1]);L.new(E.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],O.inputs['Surface']);m.materials.append(mat);o.visible_shadow=False
 return dict(qualifiedTriangles=D['qualifiedTriangles'],corroboratedTexels=D['corroboratedTexels'],candidateZfightOffsetM=offset,limits=D['limits'])


def source_station_range():
 """Bound local visibility to actual fitted training-camera path coverage.
 Distances are along the derived deck centerline, not absolute coordinates.
 """
 C=json.load(open(R/'original-corridor-middle-pudong-train-cameras-private.json'));B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);points=[];station=[]
 for region in ('third','fourth'):
  d=json.load(open(R/f'original-corridor-{region}-refined-deck-private.json'));v=np.asarray(d['vertices']).reshape(-1,31,3)[:,15,:];points.extend(v[:,:2]);station.extend(np.linspace(d['stationStart'],d['stationEnd'],len(v)))
 points=np.asarray(points);station=np.asarray(station);st=[]
 for q in C:
  p=B@np.asarray(q['cameraLocalM']);j=np.argmin(np.linalg.norm(points-p[:2],axis=1));st.append(float(station[j]))
 return (min(st),max(st))
