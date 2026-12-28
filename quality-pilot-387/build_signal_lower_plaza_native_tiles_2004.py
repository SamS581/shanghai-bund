"""Preserve exact packed lower-plaza photographic atlas texels under a
bounded global cap. Multiple original material branches and UV maps retained;
only the photo sampler is remapped. Face spans too large for one tile stay
untouched rather than silently distorting geometry."""
import bpy,numpy as np,json,sys,subprocess
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';mode=sys.argv[-1];names=('1637 continuous paving bands candidate','1658 unchanged measured local grade, joined material classes');groups=[];tiles={};images={};stride=256;halo=128;summary={}
for name in names:
 o=bpy.data.objects.get(name)
 if o is None:continue
 if o.data.users>1:o.data=o.data.copy()
 m=o.data;oldactive=m.uv_layers.active.name;materials=list(m.materials);sum0={'faces':len(m.polygons),'tiledFaces':0,'tooWideOrOutOfBounds':0,'matchedOriginalMaterials':0}
 for idx,mat in enumerate(materials):
  if not mat or not mat.use_nodes:continue
  nodes=[n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE' and n.image and 'plaza-observed-reused-old' in n.image.name]
  if not nodes:continue
  assert len(nodes)==1;n=nodes[0];im=n.image;assert im.packed_file;W,H=map(int,im.size[:]);assert max(W,H)>512;links=list(n.inputs['Vector'].links);assert len(links)==1 and links[0].from_node.type=='UVMAP'
  uvname=links[0].from_node.uv_map or oldactive;uv=m.uv_layers[uvname];pix=np.array([tuple(x.uv)for x in uv.data])*np.array([W,H]);sum0['matchedOriginalMaterials']+=1;images[im.name]=im
  for p in m.polygons:
   if p.material_index!=idx:continue
   ids=list(p.loop_indices);q=pix[ids];c=q.mean(0);ij=np.floor(np.minimum(c,np.array([W,H])-1e-6)/stride).astype(int);i,j=map(int,ij)
   x0=max(0,i*stride-halo);y0=max(0,j*stride-halo);x1=min(W,(i+1)*stride+halo);y1=min(H,(j+1)*stride+halo)
   if x1<=x0 or y1<=y0 or np.any(q.min(0)<np.array([x0,y0])-.002)or np.any(q.max(0)>np.array([x1,y1])+.002):sum0['tooWideOrOutOfBounds']+=1;continue
   key=(im.name,i,j);tiles[key]=[x0,y0,x1,y1];groups.append((o,mat,n.name,p.index,ids,q,key,oldactive));sum0['tiledFaces']+=1
 summary[name]=sum0
assert len(groups)>20 and len(images)==1,(len(groups),list(images))
im=next(iter(images.values()));W,H=map(int,im.size[:]);work=R/f'lower-plaza-native-tile-prep-{mode}-private';work.mkdir(exist_ok=True);(work/'source.bin').write_bytes(im.packed_file.data)
bounds={f'{k[1]}_{k[2]}':v for k,v in tiles.items()};(work/'bounds.json').write_text(json.dumps(bounds))
subprocess.run(['/usr/bin/python3','-c',"""from PIL import Image
from pathlib import Path
import json,sys
w=Path(sys.argv[1]);im=Image.open(w/'source.bin')
for key,(x0,y0,x1,y1) in json.loads((w/'bounds.json').read_text()).items():im.crop((x0,im.height-y1,x1,im.height-y0)).save(w/(key+'.png'))
""",str(work)],check=True)
texs={}
for key in tiles:
 tex=bpy.data.images.load(str(work/f'{key[1]}_{key[2]}.png'),check_existing=False);tex.name=f'2004 lower plaza native tile {key[1]}_{key[2]}';tex.colorspace_settings.name=im.colorspace_settings.name;tex.alpha_mode=im.alpha_mode;tex.pack();texs[key]=tex
mats={};indices={};locals={}
for o,mat,node,pid,ids,q,key,oldactive in groups:
 m=o.data
 if o.name not in locals:
  loc=m.uv_layers.new(name='Native lower plaza tile UV',do_init=True);locals[o.name]=loc.name;m.uv_layers.active=m.uv_layers[oldactive];m.uv_layers[oldactive].active_render=True
 loc=m.uv_layers[locals[o.name]]
 mk=(mat.name,key)
 if mk not in mats:
  nm=mat.copy();nm.name=f'2004 lower plaza {mat.name} tile {key[1]}_{key[2]}';n=nm.node_tree.nodes[node];n.image=texs[key];uv=nm.node_tree.nodes.new('ShaderNodeUVMap');uv.uv_map=loc.name;nm.node_tree.links.new(uv.outputs['UV'],n.inputs['Vector']);mats[mk]=nm
 ik=(o.name,mk)
 if ik not in indices:indices[ik]=len(m.materials);m.materials.append(mats[mk])
 m.polygons[pid].material_index=indices[ik];x0,y0,x1,y1=tiles[key]
 for k,(u,v)in zip(ids,q):loc.data[k].uv=((u-x0)/(x1-x0),(v-y0)/(y1-y0))
rep={'sourceAtlasDimensions':[W,H],'tileCount':len(tiles),'maxTileDimension':max(max(t[2]-t[0],t[3]-t[1])for t in tiles.values()),'tiledFaces':len(groups),'preservedGeometry':True,'nativeTexelsNotResampled':True,'objects':summary,'limits':'Only original photographic sampler remapped, existing fallback, multiple prior UV maps, geometry and untouched large/out-of-range faces preserved. Private source image stays packed.'}
print(rep,flush=True);(R/f'lower-plaza-native-tiles-{mode}-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-{mode}-lower-plaza-native-tiles-2004-trial.blend'),compress=False)
