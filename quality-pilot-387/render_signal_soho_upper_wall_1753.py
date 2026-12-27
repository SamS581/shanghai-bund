"""Fix coplanar roof-cap/body and compare a bounded photo-textured front wall with physical geometry.
No held-out image content enters the scene. The far wall is fixed in world coordinates."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-bund-soho-context-candidate';P=J/'signal-bund-soho-render-1738';O=J/'signal-soho-upper-wall-1753'
s=bpy.context.scene;c=s.camera;ag=json.load(open(A/'aggregate-audit.json'));ta=json.load(open(O/'upper-wall-public.json'));plan=json.load(open(A/'comparison-camera-plan.json'))
obj=bpy.data.objects['1738 Bund SOHO 1287050297 exact bounded replacement'];d=np.load(A/'bund-soho-0297-mesh.npz')
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
# First 8 vertices are original body box, 8..15 roof cap. Remove exact coincident cap/body side surfaces.
roof=ta['roofY'];assert len(obj.data.vertices)==len(d['vertices']);count=0
for v in list(obj.data.vertices)[:8]:
 if abs(v.co.z-roof)<.001:v.co.z=roof-6.4;count+=1
assert count==4;obj.data.update()
for m in obj.data.materials:
 p=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED')
 if 'recessed-smoky-glass' in m.name: p.inputs['Base Color'].default_value=(.32,.30,.28,1);p.inputs['Metallic'].default_value=.08
 if 'dark-glazed-spandrel' in m.name: p.inputs['Base Color'].default_value=(.21,.20,.19,1)
 if 'stone-pale-limestone' in m.name:p.inputs['Base Color'].default_value=(.67,.63,.57,1)
# Fixed bounded front quad with transparent weak texels. Set image texture to sRGB.
me=bpy.data.meshes.new('1753 observed upper SOHO facade');me.from_pydata([tuple(w(v))for v in ta['quadWorldXYZ']],[],[(0,1,2,3)]);me.update()
uv=me.uv_layers.new(name='fixed facade UV');uv.data.foreach_set('uv',np.asarray([(0,0),(1,0),(1,1),(0,1)],np.float32).ravel())
mat=bpy.data.materials.new('1753 private source-supported wall radiance');mat.use_nodes=True;nd=mat.node_tree.nodes;nd.clear();lk=mat.node_tree.links
im=nd.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(O/'soho-upper-wall-private.png'));im.image.pack();im.interpolation='Linear';im.extension='CLIP'
trans=nd.new('ShaderNodeBsdfTransparent');emit=nd.new('ShaderNodeEmission');emit.inputs['Strength'].default_value=1.;lk.new(im.outputs['Color'],emit.inputs['Color']);mix=nd.new('ShaderNodeMixShader');lk.new(im.outputs['Alpha'],mix.inputs[0]);lk.new(trans.outputs[0],mix.inputs[1]);lk.new(emit.outputs[0],mix.inputs[2]);out=nd.new('ShaderNodeOutputMaterial');lk.new(mix.outputs[0],out.inputs['Surface']);mat.cycles.emission_sampling='NONE';me.materials.append(mat);wall=bpy.data.objects.new(me.name,me);s.collection.objects.link(wall);wall.visible_shadow=False;wall.visible_diffuse=False;wall.visible_glossy=False
# Texture plane is only for view-dependent pixel appearance in a fixed bounded world location, not for casting new light.
rep={'limits':'Only the isolated bounded SOHO front wall; corrected coplanar base/cap and brighter approximate body materials. Fixed source-supported upper facade uses three training originals, no reserved colors. Scene other assets unchanged.','correctedRoofOverlapVertices':count,'actualViews':[]}
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(q):
 c.location=w(q['camera_xyz']);c.rotation_euler=(w(q['target_xyz'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['resolution'];c.data.lens=36*q['focal_px']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=q['upper_tower_suggested_crop_xyxy'];s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t});(O/'upper-wall-render-public.json').write_text(json.dumps(rep,indent=2))
for lab,a in [('physical',False),('atlas',True)]:
 wall.hide_render=not a
 for id,q in plan.items():
  if isinstance(q,dict) and q.get('role')=='appearance-reserve':look(q);render(id+'-'+lab)
# Full translated walking camera looking along the shore, same CP1738.
s.render.use_border=False;s.render.use_crop_to_border=False;row=json.load(open(J/'signal-lantern-render-1712/lantern-render-public.json'))['cameras'][0];C=np.array(row['xyz']);dens=json.load(open(J/'signal-upper-crowd-density-1727/crowd-density-public.json'));station=np.array(dens['stationAxisXZ']);T=C.copy();T[[0,2]]+=station*20;T[1]+=.4;c.location=w(C);c.rotation_euler=(w(T)-c.location).to_track_quat('-Z','Y').to_euler();c.data.lens=36*520/900;s.render.resolution_x=900;s.render.resolution_y=600;render('actual-southwalk-atlas');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-soho-upper-wall-1753.blend'))
