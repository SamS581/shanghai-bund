"""Trial corroborated coarse source-native variation on fixed vendor display planes.
Preserve prior median appearance and actual geometry, no readable invented branding.
Two actual source-defined reserve crops and a translated close walking view."""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-vendor-fixtures-1954';A=J/'signal-reintegrated-context-1941';R=json.load(open(O/'yellow-cabinet-render-public.json'));G=json.load(open(O/'yellow-cabinet-display-bake-public.json'));M=json.load(open(O/'yellow-cabinet-training-color-public.json'));s=bpy.context.scene;c=s.camera;n=np.array([-.8211092467,.5707710618]);t=np.array([.5707710618,.8211092467])
rep={'limits':'Photo-supported variation on fixed vendor display faces (source-private). Median color and existing physical geometry preserved approximately. At least two training camera agreement; coarse source resolution; no readable invented signage. Local reserve not used.','materials':[],'views':[]}
def lin(x):
 x=np.array(x);return np.where(x<.04045,x/12.92,((x+.055)/1.055)**2.4)
for P in R['placements']:
 k=P['key'];C=np.array(P['centerXZ']);Y0=P['groundY']+(.72 if k=='tallYellow'else .46);Y1=P['groundY']+P['heightM']-.04;ww=P['widthM']-.09;ll=P['lengthM']-.09
 for suffix in ['rear','inland']:
  stats=G['surfaces'][k+'-'+suffix]
  if stats['supportFrac']<.5:continue # no low-evidence side texture
  objname='1956 lit vendor cabinet '+k+' lit '+('rear panel' if suffix=='rear'else 'inland panel');ob=bpy.data.objects[objname];me=ob.data;uv=me.uv_layers.new(name='1957 fixed source-supported display UV')
  for loop in me.loops:
   V=ob.matrix_world@me.vertices[loop.vertex_index].co;d=np.array([V.x,-V.y])-C
   x=.5-(d@n)/ww if suffix=='rear'else .5-(d@t)/ll;y=(V.z-(Y0+.032))/(Y1-Y0-.064);uv.data[loop.index].uv=(float(x),float(y))
  m=me.materials[0].copy();m.name='1957 source display '+k+' '+suffix;me.materials[0]=m;N=m.node_tree.nodes;L=m.node_tree.links;b=N.get('Principled BSDF');old=np.array(b.inputs['Base Color'].default_value[:3]);e=np.array(b.inputs['Emission Color'].default_value[:3])
  img=N.new('ShaderNodeTexImage');img.image=bpy.data.images.load(str(O/f'{k}-{suffix}-display-private.png'),check_existing=True);img.image.pack();img.extension='EXTEND';uvn=N.new('ShaderNodeUVMap');uvn.uv_map=uv.name;L.new(uvn.outputs[0],img.inputs[0])
  median=lin(stats['medianSourceRGB']);target=lin(M['cabinets'][k]['medianEncodedRGB']);mult=np.clip(target/np.maximum(median,.01)*.64,.30,1.30)
  vec=N.new('ShaderNodeVectorMath');vec.operation='MULTIPLY';vec.inputs[1].default_value=tuple(mult);L.new(img.outputs[0],vec.inputs[0]);mix=N.new('ShaderNodeMixRGB');mix.inputs[0].default_value=.72;mix.inputs[1].default_value=(*old,1);L.new(vec.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],b.inputs['Base Color'])
  em=N.new('ShaderNodeMixRGB');em.inputs[0].default_value=.72;em.inputs[1].default_value=(*e,1);L.new(vec.outputs[0],em.inputs[2]);L.new(em.outputs[0],b.inputs['Emission Color'])
  rep['materials'].append({'object':ob.name,'material':m.name,'textureSupport':stats['supportFrac'],'meanScale':mult.tolist()})
def w(p):return Vector((p[0],-p[2],p[1]))
s.render.resolution_percentage=100;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
def render(name):
 s.render.filepath=str(O/(name+'.png'));t0=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'seconds':time.time()-t0});(O/'yellow-display-texture-trial-public.json').write_text(json.dumps(rep,indent=2))
for i,ap,box in [(57,A/'north-context-reserve57-public.json',(331,322,433,420)),(60,O/'cart-reserve60-public.json',(314,322,370,365))]:
 Q=json.load(open(ap));c.location=w(Q['C']);c.rotation_euler=(w(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=Q['W'];s.render.resolution_y=Q['H'];c.data.lens=36*Q['F']/Q['W'];x0,y0,x1,y1=box;s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=x0/840;s.render.border_max_x=x1/840;s.render.border_min_y=1-y1/600;s.render.border_max_y=1-y0/600;render(f'source{i}-textured-fixture-crop')
# Same close walking point as previous cabinet render.
s.render.use_border=s.render.use_crop_to_border=False;T=np.array(R['placements'][1]['centerXZ']);eyeXZ=T+5*t+4.5*n;ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];iv=ob.matrix_world.inverted();ok,p,no,ix=ob.ray_cast(iv@w([eyeXZ[0],12,eyeXZ[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30);assert ok;gy=float((ob.matrix_world@p).z);C=np.array([eyeXZ[0],gy+1.65,eyeXZ[1]]);P=np.array([T[0],gy+1.15,T[1]]);c.location=w(C);c.rotation_euler=(w(P)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=900;s.render.resolution_y=562;c.data.lens=36*620/1050;render('eye-fixtures-textured')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-north-fixtures-textured-1957.blend'))
