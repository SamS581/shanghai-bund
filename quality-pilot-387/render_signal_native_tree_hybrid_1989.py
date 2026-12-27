"""Conservative hybrid: retain source-constrained leaf geometry as needed,
and introduce natural branches/leaf texture without replacing validated volume."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector,Matrix
O=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(O/'local-canopy-calibrated-private.npz');C,A,K=Q['C'],Q['frame'],Q['K'];s=bpy.context.scene;cam=s.camera
new=[o for o in s.objects if o.name.startswith('1989 natural representative roadside tree')];assert len(new)==2
old=[o for o in s.objects if o.name.startswith(('1984 adjacent new source bounded','1984 fill new source bounded'))]
assert len(old)==2
# Use actual tree leaf vertex occupancy to remove duplicate inner leaf groups;
# far smaller co-located leaf volumes remain, rather than full dense overlay.
cells=set();spacing=.35
for o in new:
 M=np.array(o.matrix_world);M[2,:3]*=.93;o.matrix_world=Matrix(M);bpy.context.view_layer.update()
 a=np.empty(len(o.data.vertices)*3,dtype=np.float32);o.data.vertices.foreach_get('co',a);a=a.reshape(-1,3)
 world=a@M[:3,:3].T+M[:3,3];ix=np.floor(world/spacing).astype(np.int32)
 cells.update(map(tuple,np.unique(ix,axis=0)))
rec=[]
for o in old:
 me=o.data;V=np.empty(len(me.vertices)*3,dtype=np.float32);me.vertices.foreach_get('co',V);V=V.reshape(-1,3);assert len(V)%7==0 and len(me.polygons)==(len(V)//7)*6
 M=np.array(o.matrix_world);cent=V.reshape(-1,7,3).mean(1);world=cent@M[:3,:3].T+M[:3,3];ix=np.floor(world/spacing).astype(np.int32)
 retained=np.array([tuple(x) not in cells for x in ix]);keep=retained.nonzero()[0]
 nv=V.reshape(-1,7,3)[keep].reshape(-1,3);base=np.arange(len(keep))*7;F=np.stack([np.repeat(base,6)+np.tile(np.arange(6),len(base)),np.repeat(base,6)+np.tile((np.arange(6)+1)%6,len(base)),np.repeat(base+6,6)],axis=1)
 mi=np.empty(len(me.polygons),dtype=np.int32);me.polygons.foreach_get('material_index',mi);mi=mi.reshape(-1,6)[keep].ravel()
 n=bpy.data.meshes.new('1989 source-constrained inner leaves, nonoverlap');n.from_pydata(nv.tolist(),[],F.tolist());n.update()
 for mat in me.materials:n.materials.append(mat)
 n.polygons.foreach_set('material_index',mi);o.data=n;o.hide_render=False
 rec.append({'sourceLeafGroups':len(retained),'retainedGroups':int(retained.sum())})
# Undo excessive dark tint on natural leaf texture; preserve alpha and source normals.
for m in new[0].data.materials:
 if 'leaves' in m.name:
  mix=next(n for n in m.node_tree.nodes if n.type=='MIX_RGB'and n.blend_type=='MULTIPLY');mix.inputs[2].default_value=(.78,.95,.65,1)
# save candidate before independent renders.
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-native-tree-hybrid-1989-trial.blend'))
report=json.load(open(O/'native-tree-1989-render-public.json'));views=[]
def w(a):return Vector((a[0],-a[2],a[1]))
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.render.use_persistent_data=False;s.render.resolution_x=1800;s.render.resolution_y=1200;s.render.resolution_percentage=50;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*K[0,0]/1800;frame=np.array([w(v)for v in A]);cam.rotation_euler=Matrix(np.column_stack([frame[0],-frame[1],-frame[2]])).to_euler()
for i in [64,66]:
 x,y,X,Y=next(v['crop']for v in report['views']if v['wholePhotoReserve']==i);cam.location=w(C[i]);s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
 bpy.context.view_layer.update();s.render.filepath=str(O/f'native-tree-reserve{i}-hybrid-private.png');t=time.time();bpy.ops.render.render(write_still=True);views.append({'wholePhotoReserve':i,'crop':[x,y,X,Y],'variant':'hybrid','seconds':time.time()-t})
(O/'native-tree-1989-hybrid-public.json').write_text(json.dumps({'limits':'Conservative inner source-constrained leaf mesh kept outside occupied natural representative tree asset cells; lowered natural crown 7%, adjusted material tint, no claim individually measured leaves.','occupancyCellM':spacing,'groups':rec,'views':views},indent=2))
