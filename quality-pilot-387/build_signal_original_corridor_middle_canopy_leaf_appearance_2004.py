"""Material-only scoped source-warm leaf color on retained exact tree silhouette.
Keep licensed leaf maps, UVs, alpha, geometry, source-backed hull, trunks,
actual lighting and neighbors untouched. No invented self-light or new layers."""
import bpy,json,numpy as np
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build():
 I=json.loads((R/'original-corridor-middle-canopy-cache-inventory-private.json').read_text());C=json.loads((R/'original-corridor-middle-west-canopy-cameras-private.json').read_text())
 # Source-only dark warm foliage palette from core training cameras. It is a
 # hue reference, NOT calibrated leaf reflectance. Preserve source asset
 # per-texel luminance/structure via color mixing, not constant dark paint.
 a=np.array([q['vegetationMedianRGB']for q in C if q['role']=='train'and q['row']in(76,78,80,82)])/255.;rgb=np.median(a,axis=0);lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);target=lin/lin.max()*.18
 names=[q['name']for q in I['objects']if (q['name'].startswith('2004 district inferred broadleaf tree ') or q['name'].startswith('2004 additional mature canopy foliage '))and not q['hiddenRender']];assert len(names)==24
 groups={};edits=[]
 for n in names:
  ob=bpy.data.objects[n];assert ob.instance_type=='COLLECTION' and ob.instance_collection and not ob.hide_render;col=ob.instance_collection
  if col.name not in groups:
   new=bpy.data.collections.new(col.name+' CP1298 scoped source leaf appearance');new.instance_offset=col.instance_offset;assert len(col.all_objects)==1
   for child in col.all_objects:
    assert child.type=='MESH';clone=child.copy();clone.data=child.data.copy();new.objects.link(clone);changed=[]
    for i,old in enumerate(list(clone.data.materials)):
     if not old or not old.use_nodes or not any(k in old.name.lower()for k in ('leaves','leaf','foliage')):continue
     mat=old.copy();mat.name=old.name+' CP1298 source warm appearance';clone.data.materials[i]=mat;N=mat.node_tree.nodes;L=mat.node_tree.links
     for p in [q for q in N if q.type=='BSDF_PRINCIPLED']:
      base=p.inputs['Base Color'];mix=N.new('ShaderNodeMixRGB');mix.blend_type='COLOR';mix.inputs[0].default_value=.45;mix.inputs[2].default_value=(*target,1.)
      if base.is_linked:L.new(base.links[0].from_socket,mix.inputs[1])
      else:mix.inputs[1].default_value=base.default_value
      L.new(mix.outputs[0],base)
      # Retain original PBR maps. Only physically bound unlinked constant
      # surface channels; retain alpha and existing transparency connections.
      rough=p.inputs['Roughness'];spec=p.inputs['Specular IOR Level']
      if not rough.is_linked:rough.default_value=float(np.clip(rough.default_value,.60,.80))
      if not spec.is_linked:spec.default_value=float(np.clip(spec.default_value,.22,.38))
      sub=p.inputs['Subsurface Weight']
      if not sub.is_linked and sub.default_value==0 and 'Subsurface Scale'in p.inputs:sub.default_value=.02;p.inputs['Subsurface Scale'].default_value=.004
     changed.append(dict(material=old.name,copy=mat.name))
    assert changed;edits.append(dict(collection=col.name,leafMaterials=changed,exactVertexCount=len(clone.data.vertices),exactFaceCount=len(clone.data.polygons),unchangedVertexPositions=True,unchangedUVAndAlpha=True))
   groups[col.name]=new
  ob.instance_collection=groups[col.name]
 bpy.context.view_layer.update();return dict(scopedInstances=len(names),uniqueCollectionCopies=len(groups),leafMaterialEdits=edits,sourceTrainingMedianSRGB=rgb.tolist(),sourceHueProxyLinear=target.tolist(),hueMix=.45,geometryAndAlphaUnchanged=True,lightingUnchanged=True,limits='Material-only hue reference from actual source dark warm leaves; lighting unchanged, not absolute leaf reflectance or actual species. Source texture variation, alpha and silhouettes retained.')
