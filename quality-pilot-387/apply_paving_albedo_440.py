"""Switch physical pavement texture inputs from captured radiance to
approximate de-lit diffuse albedo; retain physical lighting, source alpha,
roughness, joints and normal maps. No emissive ground."""
import bpy,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';rec={(q['kind'],q['tile']):q for q in json.load(open(p/'paving-albedo-440/manifest.json'))['tiles']};bindings=[]
for o in bpy.data.objects:
 if not o.name.startswith('photographic paving band '):continue
 tile=o.name.split()[-1];mat=o.data.materials[0];n=mat.node_tree.nodes
 for u in n:
  if u.type!='UVMAP' or u.uv_map not in ('UVMap','MeasuredGrainUV'):continue
  for link in u.outputs[0].links:
   tex=link.to_node
   if tex.type!='TEX_IMAGE' or tex.image is None:continue
   kind='native' if u.uv_map=='MeasuredGrainUV' else 'coherent';r=rec.get((kind,tile))
   if not r:continue
   scale=None
   for lnk in tex.outputs['Color'].links:
    q=lnk.to_node
    if q.type=='VECT_MATH' and q.operation=='SCALE':scale=q
   if scale is None:continue
   old=tex.image;new=bpy.data.images.load(str(Path.cwd()/r['file']),check_existing=True);bindings.append((tex,old,new,scale,float(scale.inputs['Scale'].default_value)))
assert len(bindings)==19,len(bindings)
def set_albedo(enabled):
 for tex,old,new,scale,w in bindings:tex.image=new if enabled else old;scale.inputs['Scale'].default_value=1.0 if enabled else w
set_albedo(True)
