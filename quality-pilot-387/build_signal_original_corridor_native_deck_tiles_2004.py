"""Apply source-native bounded 2cm regional atlas tiles. Exact section-based
face assignment and separate UVs, no geometry change. All images <=1024px
so existing renderer simplify limit cannot downsample away the native
stone detail. Prior material remains a fallback outside source masks."""
import bpy,numpy as np,json
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(region='fourth'):
 assert region in ('third','fourth','fifth','sixth');stem=f'original-corridor-{region}';D=json.load(open(R/f'{stem}-native-deck-tile-metrics-private.json'));G=json.load(open(R/f'{stem}-refined-deck-private.json'));o=bpy.data.objects.get(f'2004 {region} corridor corridor refined upper promenade paving');assert o and o.type=='MESH';mesh=o.data;assert len(mesh.polygons)==len(G['faces'])
 old=mesh.materials[0];sourceUV=np.asarray(G['uv'],float);assert len(sourceUV)==len(mesh.vertices);activeName=mesh.uv_layers.active.name if mesh.uv_layers.active else None;uv=mesh.uv_layers.new(name=f'2004 {region} native source tile UV');assigned=0
 for t in D['tiles']:
  i=t['index'];a=t['sectionStart']*30;b=t['sectionEnd']*30;lo=t['uStart'];hi=t['uEnd'];assert max(t['texturePixels'])<=1024 and hi>lo
  m=old.copy();m.name=f'2004 {region} native observed stone tile {i}';N,L=m.node_tree.nodes,m.node_tree.links;changed=0
  for n in N:
   if n.type=='UVMAP' and n.uv_map=='original corridor native source atlas':n.uv_map=uv.name
   if n.type!='TEX_IMAGE' or not n.image:continue
   name=n.image.name
   which='atlas-private.jpg' if f'{stem}-refined-deck-source-atlas' in name else ('mask-private.png' if f'{stem}-refined-deck-source-mask' in name else None)
   if which:
    n.image=bpy.data.images.load(str(R/f'{stem}-native-tile-{i}-{which}'),check_existing=True)
    if 'mask' in which:n.image.colorspace_settings.name='Non-Color'
    n.image.pack();n.extension='EXTEND';n.interpolation='Linear';changed+=1
  assert changed==2,changed
  mesh.materials.append(m);index=len(mesh.materials)-1
  for p in mesh.polygons[a:b]:
   p.material_index=index
   for k in p.loop_indices:
    u,v=sourceUV[mesh.loops[k].vertex_index];lu=(u-lo)/(hi-lo);assert -.001<=lu<=1.001,(i,p.index,mesh.loops[k].vertex_index,u,lo,hi);uv.data[k].uv=(float(np.clip(lu,0,1)),float(v))
  assigned+=b-a
 assert assigned==len(mesh.polygons)
 if activeName:mesh.uv_layers.active=mesh.uv_layers[activeName]
 bpy.context.view_layer.update();return dict(region=region,tileCount=D['tileCount'],assignedFaces=assigned,geometryChanged=False,maxImageDimension=max(max(q['texturePixels'])for q in D['tiles']),sourceSupportedAreaM2=D['sourceSupportedAreaM2'],sourceSupportedTexels=D['supportedTexels'],limits='Native source training photo pixels selected on already-fitted physical grid. Source masks preserved and underlying physical material unchanged; independent render test needed.')
