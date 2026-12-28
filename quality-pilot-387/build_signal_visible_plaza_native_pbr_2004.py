"""Trial full native texel resolution in active, repeating scanned plaza PBR maps.
Keep physical repeat width, normal-map tangent UV, exact geometry, and lighting.
Padded deterministic UDIM tiles avoid hard seams at internal/repeated boundaries.
Only active physical repeat atlas nodes are replaced (no source-photo invention).
"""
import bpy, numpy as np, json, sys, math, subprocess, hashlib
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'; mode=sys.argv[-1]
assert mode in ('day','dusk','night')
obs=[bpy.data.objects[x] for x in ('1990 lower plaza calibrated observed surface','1992 source-informed lower plaza curb extension')]
UV='Rotated physical 1.5m scanned pavement';work=R/f'plaza-native-pbr-{mode}-private';work.mkdir(exist_ok=True)
materials={m.name:m for o in obs for m in o.data.materials if m and m.use_nodes}; packed={};records=[]

def graph(uvnode,nt,W,H,tw,th,pad):
 n=nt.nodes;L=nt.links
 def vect(op,first,scale=None,second=None):
  a=n.new('ShaderNodeVectorMath');a.operation=op;L.new(first,a.inputs[0]);
  if scale is not None:a.inputs['Scale'].default_value=scale
  if second is not None:
   if isinstance(second,tuple):a.inputs[1].default_value=second
   else:L.new(second,a.inputs[1])
  return a.outputs['Vector']
 f=vect('FRACTION',uvnode);q=vect('MULTIPLY',f,second=(W/tw,H/th,0));ix=vect('FLOOR',q);loc=vect('FRACTION',q);s=vect('MULTIPLY',loc,second=(tw/(tw+2*pad),th/(th+2*pad),0));s=vect('ADD',s,second=(pad/(tw+2*pad),pad/(th+2*pad),0));return vect('ADD',ix,second=s)

for mat in materials.values():
 nt=mat.node_tree
 for node in list(nt.nodes):
  if node.type!='TEX_IMAGE' or not node.image or node.extension!='REPEAT':continue
  links=list(node.inputs['Vector'].links)
  if len(links)!=1 or links[0].from_node.type!='UVMAP' or links[0].from_node.uv_map!=UV:continue
  im=node.image;W,H=map(int,im.size[:]);assert im.packed_file and W>=1024 and H>=1024
  if im.name not in packed:
   nx,ny=math.ceil(W/480),math.ceil(H/480);tw,th=math.ceil(W/nx),math.ceil(H/ny);pad=8;assert nx<=10 and tw+2*pad<=512 and th+2*pad<=512
   d=work/f'map-{len(packed)}';d.mkdir(exist_ok=True);(d/'source.bin').write_bytes(im.packed_file.data)
   subprocess.run(['/usr/bin/python3','-c', '''from pathlib import Path
from PIL import Image
import numpy as np,sys
p=Path(sys.argv[1]);W,H,nx,ny,tw,th,pad=map(int,sys.argv[2:]);a=np.asarray(Image.open(p/'source.bin'))
assert a.shape[:2]==(H,W)
for j in range(ny):
 for i in range(nx):
  x=np.arange(i*tw-pad,(i+1)*tw+pad)%W
  y=(H-1-np.arange((j+1)*th+pad-1,j*th-pad-1,-1))%H
  Image.fromarray(a[y[:,None],x[None,:]]).save(p/f'tile_{1001+i+10*j}.png')
''',str(d),*map(str,(W,H,nx,ny,tw,th,pad))],check=True)
   tex=bpy.data.images.load(str(d/'tile_1001.png'),check_existing=False);tex.name=f'2004 native packed plaza scan {im.name}';tex.source='TILED';tex.filepath=str(d/'tile_<UDIM>.png')
   for j in range(ny):
    for i in range(nx):
     k=1001+i+j*10
     if k not in [x.number for x in tex.tiles]:tex.tiles.new(k)
   tex.reload();tex.colorspace_settings.name=im.colorspace_settings.name;tex.alpha_mode=im.alpha_mode;tex.pack();assert len(tex.packed_files)==nx*ny,(len(tex.packed_files),nx*ny)
   packed[im.name]=(tex,W,H,tw,th,pad);records.append({'sourceDimensions':[W,H],'tileGrid':[nx,ny],'packedFiles':len(tex.packed_files),'paddedTileDimensions':[tw+2*pad,th+2*pad],'colorSpace':im.colorspace_settings.name,'sourceSHA256':hashlib.sha256(im.packed_file.data).hexdigest()})
  tex,W,H,tw,th,pad=packed[im.name];v=graph(links[0].from_socket,nt,W,H,tw,th,pad);nt.links.new(v,node.inputs['Vector']);node.image=tex
  print('native scan map',mat.name,node.name,tex.name,flush=True)
assert len(packed)>=3
report={'mode':mode,'sourceGeometryUnchanged':True,'physicalRepeatWidthM':1.5,'nativeActiveMapCount':len(packed),'maps':records,'limits':'Native retained CC0 scan texture maps, explicit 8px wrap padding. Scene geometry, original UV, PBR parameters and lighting unchanged; no photo-specific real-world new texture claim.'}
(R/f'visible-plaza-native-pbr-{mode}-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True);bpy.context.preferences.filepaths.save_version=0;bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-visible-plaza-native-pbr-2004-trial.blend'),compress=False)
