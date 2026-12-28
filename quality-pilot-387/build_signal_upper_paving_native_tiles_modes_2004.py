"""Preserve native packed source atlas texels in bounded overlapping tiles.
The global render texture cap previously shrank a very tall atlas. Each
triangle retains original positions, parent UVs and material graph; only
the primary photo image socket receives a remapped local UV. No synthetic
photo fill or increased texture resolution."""
import bpy,numpy as np,json,sys,subprocess
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
mode=sys.argv[-1] if sys.argv[-1] in ('day','night','dusk') else 'dusk'
o=bpy.data.objects['1656 upper path scoped to fitted landward edge']
if o.data.users>1:o.data=o.data.copy()
m=o.data
m.calc_loop_triangles()
verts=np.array([tuple(o.matrix_world@v.co) for v in m.vertices],np.float32)
tri=np.array([tuple(t.vertices) for t in m.loop_triangles],np.int32)
np.savez_compressed(R/'upper-paving-triangle-projection-private.npz',vertices=verts,triangles=tri)
original=m.materials[0];node=original.node_tree.nodes['Image Texture'];im=node.image
assert im.packed_file and len(m.materials)==1
W,H=im.size[:];assert W>=500 and H>5000,(W,H)
old=m.uv_layers.active;old_name=old.name
uv=np.array([tuple(x.uv) for x in old.data]);dims=np.array([W,H]);pix=uv*dims
groups={};stride=256;pad=128
for poly in m.polygons:
 p=pix[list(poly.loop_indices)];center=p.mean(axis=0);i,j=np.floor(np.minimum(center,dims-1e-6)/stride).astype(int)
 groups.setdefault((int(i),int(j)),[]).append(poly.index)
tiles={}
for i,j in groups:
 x0=max(0,i*stride-pad);y0=max(0,j*stride-pad);x1=min(W,(i+1)*stride+pad);y1=min(H,(j+1)*stride+pad)
 assert x1-x0<=512 and y1-y0<=512
 for k in groups[i,j]:
  p=pix[list(m.polygons[k].loop_indices)]
  assert np.all(p.min(axis=0)>=[x0-.002,y0-.002]) and np.all(p.max(axis=0)<=[x1+.002,y1+.002]),(i,j,k,p)
 tiles[f'{i}_{j}']=[x0,y0,x1,y1]
work=R/f'native-paving-tile-prep-{mode}-private';work.mkdir(exist_ok=True);(work/'source.bin').write_bytes(im.packed_file.data);(work/'bounds.json').write_text(json.dumps(tiles))
# Use Pillow on packed PNG bytes so byte colors and alpha stay unchanged.
subprocess.run([sys.executable if 'python' in Path(sys.executable).name else '/usr/bin/python3','-c',"""from PIL import Image
import json,sys
from pathlib import Path
w=Path(sys.argv[1]);im=Image.open(w/'source.bin')
for key,(x0,y0,x1,y1) in json.loads((w/'bounds.json').read_text()).items():
 im.crop((x0,im.height-y1,x1,im.height-y0)).save(w/(key+'.png'))
""",str(work)],check=True)
local=m.uv_layers.new(name='Native source tile UV',do_init=True)
for (i,j),faces in groups.items():
 key=f'{i}_{j}';x0,y0,x1,y1=tiles[key];tex=bpy.data.images.load(str(work/(key+'.png')),check_existing=False)
 tex.name='2004 native paving tile '+key;tex.colorspace_settings.name=im.colorspace_settings.name;tex.alpha_mode=im.alpha_mode;tex.pack()
 mat=original.copy();mat.name='2004 native upper paving '+key;n=mat.node_tree.nodes['Image Texture'];n.image=tex
 t=mat.node_tree.nodes.new('ShaderNodeUVMap');t.uv_map=local.name;mat.node_tree.links.new(t.outputs['UV'],n.inputs['Vector'])
 index=len(m.materials);m.materials.append(mat)
 for fid in faces:
  poly=m.polygons[fid];poly.material_index=index
  for k in poly.loop_indices:local.data[k].uv=((pix[k,0]-x0)/(x1-x0),(pix[k,1]-y0)/(y1-y0))
# All other UV-driven shaders must retain their original UV.
m.uv_layers.active=m.uv_layers[old_name];m.uv_layers[old_name].active_render=True
texels=sum((a[2]-a[0])*(a[3]-a[1]) for a in tiles.values());report={'vertices':len(m.vertices),'faces':len(m.polygons),'tileCount':len(tiles),'nativeAtlasDimensions':[W,H],'maxTileDimension':max(max(a[2]-a[0],a[3]-a[1]) for a in tiles.values()),'overlappingTexels':texels,'allFacesCovered':sum(map(len,groups.values()))==len(m.polygons),'geometryUnchanged':True,'sourceTexelsNotResampled':True,'limits':'Tile duplication is bounded; changes only primary native-photo mapping. Other material branches and geometry retain their original UVs. Source atlas private.'}
print(report,flush=True);(R/f'upper-paving-native-tiles-{mode}-public.json').write_text(json.dumps(report,indent=2))
bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-upper-deck-native-tiles-2004-trial.blend'),compress=False)
