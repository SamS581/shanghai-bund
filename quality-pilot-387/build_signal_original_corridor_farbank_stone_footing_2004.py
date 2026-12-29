"""Source-qualified two physically grounded lower-bank solid strip candidates.
Native scene depth audit first, no duplicate front or obstructed source
geometry removed. Source front image is camera-only appearance on physical
geometry; no new actual light source. Unseen thickness/back inferred."""
import bpy,numpy as np,json
from pathlib import Path
from collections import Counter
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(apply=False):
 D=json.load(open(R/'original-corridor-farbank-stone-footing-texture-prep-private.json'));F=json.load(open(R/'original-corridor-farbank-stone-footing-fit-private.json'));assert F['passHeldout']and all(q['passHeldoutTexture']for q in D)
 # Only selected CP1303 geometry, no experimental ripple or skyline ribbon.
 datum=F['bankLine'][2]
 for name in ('2004 public-map north scenic water','1691 separate physical trial water datum'):
  o=bpy.data.objects[name];assert abs((o.matrix_world@o.data.vertices[0].co).z-datum)<.001
 s=bpy.context.scene;C={q['row']:q for q in json.load(open(R/'original-corridor-waterline-farbank-holdout-cameras-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);dep=bpy.context.evaluated_depsgraph_get();aud=[]
 for q in D:
  V=np.asarray(q['vertices']);assert abs(V[0,2]-(datum-.2))<.001 and abs(V[1,2]-V[0,2])<.001 and q['heightAboveConditionalWaterM']>1.
  hitrec=[];counts=Counter();names=Counter()
  # Two source viewpoints spanning substantially different positions,
  # no new textures/geometry used for depth qualification. Existing true
  # occluders remain; do not create coplanar duplicates.
  for idx in sorted(C)[::2]:
   O=Vector(B@np.asarray(C[idx]['cameraLocalM']))
   for u in np.linspace(.04,.96,12):
    for v in (.28,.55,.84):
     P=Vector((1-u)*V[0]+u*V[1]+v*(V[3]-V[0]));d=P-O;length=d.length;d.normalize();hit,loc,no,ix,o,mat=s.ray_cast(dep,O,d,distance=length+5.)
     if not hit:kind='missing'
     else:
      delta=(loc-O).length-length;names[o.name]+=1
      kind='occluded' if delta<-.7 else 'duplicate' if delta<.7 else 'behind'
     counts[kind]+=1;hitrec.append(dict(view=idx,u=float(u),v=v,kind=kind,priorObject=o.name if hit else None,priorDistanceDeltaM=float((loc-O).length-length) if hit else None))
  total=sum(counts.values());new=(counts['missing']+counts['behind'])/total;dup=counts['duplicate']/total
  # Predeclared conservative duplicate-geometry gate for separate spans.
  qualify=new>=.30 and dup<=.25
  aud.append(dict(index=q['index'],lengthM=q['lengthM'],physicalFootingHeightM=q['heightAboveConditionalWaterM'],count=total,priorDepthKinds=dict(counts),newSurfaceFraction=new,nearDuplicateFraction=dup,priorObjectCounts=dict(names),depthGate=qualify,probes=hitrec))
 report=dict(footings=aud,passedSpans=[q['index']for q in aud if q['depthGate']],limits='Native depth qualification source rays, no scene render yet. Existing near occluders preserved, no removals. Inferred hidden thickness, camera-only photographic radiance front, no new light.')
 (R/'original-corridor-farbank-stone-footing-native-depth-audit-private.json').write_text(json.dumps(report,indent=2))
 if not apply:return report
 assert report['passedSpans']==[1],'Only the independently qualified 102m span may be built; preserve rejected 66m span'
 for q in D:
  if q['index']not in report['passedSpans']:continue
  V=np.asarray(q['vertices']);V=np.concatenate([V,V+np.asarray(q['backVector'])]);name=f"2004 source-grounded lower bank footing span {q['index']}";mesh=bpy.data.meshes.new(name);mesh.from_pydata(V.tolist(),[],[[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]]);mesh.update();ob=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(ob)
  U=mesh.uv_layers.new(name='Corroborated footing source front coordinate');bottom=-.2/q['heightAboveConditionalWaterM'];uv=[(0,bottom),(1,bottom),(1,1),(0,1)]
  for l in mesh.polygons[0].loop_indices:U.data[l].uv=uv[mesh.loops[l].vertex_index]
  # Source photos establish distant dusk appearance rather than actual stone
  # albedo. Use measured photographic front for camera rays alone, noncamera
  # rays remain rough diffuse stone, no added radiometric emitter.
  front=bpy.data.materials.new(name+' source front');front.use_nodes=True;N,L=front.node_tree.nodes,front.node_tree.links;N.clear();O=N.new('ShaderNodeOutputMaterial');U0=N.new('ShaderNodeUVMap');U0.uv_map=U.name;I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(R/q['texture']),check_existing=True);I.image.pack();I.extension='EXTEND';L.new(U0.outputs[0],I.inputs[0]);P=N.new('ShaderNodeBsdfPrincipled');P.inputs['Roughness'].default_value=.86;L.new(I.outputs['Color'],P.inputs['Base Color']);E=N.new('ShaderNodeEmission');L.new(I.outputs['Color'],E.inputs[0]);LP=N.new('ShaderNodeLightPath');M=N.new('ShaderNodeMixShader');L.new(LP.outputs['Is Camera Ray'],M.inputs[0]);L.new(P.outputs[0],M.inputs[1]);L.new(E.outputs[0],M.inputs[2]);L.new(M.outputs[0],O.inputs['Surface']);mesh.materials.append(front)
  back=bpy.data.materials.new(name+' inferred rough stone backing');back.use_nodes=True;P=back.node_tree.nodes.get('Principled BSDF');rgb=np.asarray(q['medianSourceRGB']);lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);P.inputs['Base Color'].default_value=(*(.75*lin),1.);P.inputs['Roughness'].default_value=.9;mesh.materials.append(back)
  for p in mesh.polygons[1:]:p.material_index=1
 bpy.context.view_layer.update();return report
