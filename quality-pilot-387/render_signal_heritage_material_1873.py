"""Test observed fabric and stone reflectance on existing exact physical geometry.
No new world geometry or photo emission. Existing lighting preserved; compare three reserves."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-adjacent-heritage-source-1860';O=J/'signal-adjacent-heritage-material-1873';O.mkdir(exist_ok=True);s=bpy.context.scene;c=s.camera;bpy.context.view_layer.update()
cams={q['row']:q for q in json.load(open(A/'heritage-cameras-public.json'))['views']}
def w(v):return Vector((v[0],-v[2],v[1]))
def xyz(v):return [v[0],v[2],-v[1]]
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.15;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
crop=[240,290,725,720];res=[62,69,70];rep={'limits':'Geometry unchanged; source-relative nonemissive material on specific front faces only, stable source support and unsupported fallback. Three actual local reserve crops.','cropXYXY':crop,'reserves':res,'actualViews':[]}
def look(i):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':name,'seconds':time.time()-t});(O/'heritage-material-render-public.json').write_text(json.dumps(rep,indent=2))
for i in res:look(i);render(f'{i}-baseline')
def attach(ob,idx,atlas,meta,label,selector):
 a,b=np.asarray(meta['frontXZ']);t=b-a;L=np.linalg.norm(t);t/=L;n=np.array([-t[1],t[0]]);y0,y1=meta['heightRange']
 mat=ob.data.materials[idx].copy();mat.name='1873 '+label;nodes=mat.node_tree.nodes;links=mat.node_tree.links;bsdf=next(n for n in nodes if n.type=='BSDF_PRINCIPLED');src=bsdf.inputs['Base Color'].links[0].from_socket if bsdf.inputs['Base Color'].is_linked else None;color=tuple(bsdf.inputs['Base Color'].default_value)
 tex=nodes.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(atlas));tex.image.pack();tex.extension='CLIP';uvname='UV 1873 '+label;u=nodes.new('ShaderNodeUVMap');u.uv_map=uvname;links.new(u.outputs['UV'],tex.inputs['Vector']);mix=nodes.new('ShaderNodeMixRGB');links.new(tex.outputs['Alpha'],mix.inputs[0])
 if src is not None:links.new(src,mix.inputs[1])
 else:mix.inputs[1].default_value=color
 links.new(tex.outputs['Color'],mix.inputs[2]);links.new(mix.outputs[0],bsdf.inputs['Base Color'])
 ob.data.materials.append(mat);newidx=len(ob.data.materials)-1;uv=ob.data.uv_layers.new(name=uvname);V=np.array([xyz(ob.matrix_world@v.co)for v in ob.data.vertices]);count=0
 for f in ob.data.polygons:
  if f.material_index!=idx:continue
  p=V[list(f.vertices)];ce=p.mean(0);nn=np.cross(p[1]-p[0],p[2]-p[0]);nn/=max(np.linalg.norm(nn),1e-8);along=(ce[[0,2]]-a)@t;off=(ce[[0,2]]-a)@n
  if not selector(along,off,ce,nn,n):continue
  f.material_index=newidx;count+=1
  for li in f.loop_indices:
   v=V[ob.data.loops[li].vertex_index];uv.data[li].uv=(float((v[[0,2]]-a)@t/L),float((v[1]-y0)/(y1-y0)))
 ob.data.update();return count
stoneDir=J/'signal-adjacent-heritage-stone-1869';sm=json.load(open(stoneDir/'heritage-stone-public.json'))
stone=bpy.data.objects['1665 physical coherent near-context facade bodies'];rep['stoneAssignedFaces']=attach(stone,0,stoneDir/'front-heritage-stone-private.png',sm,'observed heritage stone',lambda along,off,ce,nn,n: 0<=along<=13.5 and -.5<off<2 and nn[[0,2]]@n>.8)
gableDir=J/'signal-adjacent-heritage-gable-1869';gm=json.load(open(gableDir/'heritage-gable-material-public.json'));gable=bpy.data.objects['1679 source constrained adjoining gable wing'];rep['clothAssignedFaces']=attach(gable,2,gableDir/'front-gable-cloth-private.png',gm,'observed draped heritage cloth',lambda along,off,ce,nn,n: -.5<=along<=14.5 and abs(off)<1.5 and abs(nn[[0,2]]@n)>.75)
assert rep['stoneAssignedFaces']>50 and rep['clothAssignedFaces']>100,rep
for i in res:look(i);render(f'{i}-candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-heritage-material-1873.blend'))
