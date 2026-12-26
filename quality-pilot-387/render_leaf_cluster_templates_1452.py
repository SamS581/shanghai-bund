"""Actual isolated physical 3D canopy cluster test, same perspective and
light for sparse/medium/dense. No image synthesis or source photo match.
No actual route placement yet."""
import bpy,json,math,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/route-native-canopy-1410/leaf-clusters-1452';o=p/'actual-isolated';o.mkdir(exist_ok=True);D=json.load(open(p/'leaf-clusters-1452-public.json'));bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.samples=64;s.cycles.use_denoising=False;s.render.resolution_x=512;s.render.resolution_y=512;s.render.resolution_percentage=100;s.view_settings.view_transform='Standard';s.render.film_transparent=False;s.render.image_settings.file_format='PNG'
world=bpy.data.worlds.new('1452 neutral physical daylight');world.use_nodes=True;world.node_tree.nodes.get('Background').inputs[0].default_value=(.59,.72,.82,1);world.node_tree.nodes.get('Background').inputs[1].default_value=.65;s.world=world
def area(n,loc,power,color,size):
 l=bpy.data.lights.new(n,'AREA');l.energy=power;l.color=color;l.shape='DISK';l.size=size;o=bpy.data.objects.new(n,l);s.collection.objects.link(o);o.location=loc;o.rotation_euler=(Vector((0,0,0))-o.location).to_track_quat('-Z','Y').to_euler()
area('key',(-1,-2,3),160,(1,.94,.81),2.0);area('fill',(2,1,.7),70,(.77,.89,1),1.2)
colors=[(.040,.066,.019),(.060,.095,.025),(.074,.117,.035)]
mat=[]
for i,c in enumerate(colors):
 m=bpy.data.materials.new('leaf tone '+str(i));m.use_nodes=True;n=m.node_tree.nodes;L=m.node_tree.links;b=n.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=.72;b.inputs['Subsurface Weight'].default_value=.03;t=n.new('ShaderNodeBsdfTranslucent');t.inputs[0].default_value=(*np.array(c)*1.25,1);mx=n.new('ShaderNodeMixShader');mx.inputs[0].default_value=.15;L.new(b.outputs[0],mx.inputs[1]);L.new(t.outputs[0],mx.inputs[2]);L.new(mx.outputs[0],n.get('Material Output').inputs['Surface']);mat.append(m)
b=bpy.data.materials.new('fine twig bark');b.use_nodes=True;b.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(.070,.050,.030,1);b.node_tree.nodes.get('Principled BSDF').inputs['Roughness'].default_value=.87;mat.append(b)
ca=bpy.data.cameras.new('isolated physical leaf camera');c=bpy.data.objects.new('isolated physical leaf camera',ca);s.collection.objects.link(c);s.camera=c;c.data.sensor_width=36;c.data.lens=85
rows=[]
for style in ('sparse','medium','dense'):
 q=next(q for q in D['rows'] if q['style']==style and q['variant']==0);a=np.load(p/q['file']);V=a['V'];F=a['F'];M=a['M'];m=bpy.data.meshes.new(style);m.from_pydata(V.tolist(),[],F.tolist());m.update();[m.materials.append(x) for x in mat];m.polygons.foreach_set('material_index',M.astype('i4'));m.polygons.foreach_set('use_smooth',np.ones(len(F),'?'));ob=bpy.data.objects.new(style,m);s.collection.objects.link(ob)
 for j,loc in enumerate([(1.5,-2.0,.65),(-2.0,1.6,1.25)]):
  c.location=loc;c.rotation_euler=(Vector((0,0,0))-c.location).to_track_quat('-Z','Y').to_euler();f=o/(style+'-'+str(j)+'.png');s.render.filepath=str(f)
  if not f.exists():bpy.ops.render.render(write_still=True)
  assert f.stat().st_size>10000;rows.append({'style':style,'sourceGeometryTriangles':q['triangles'],'leafCount':q['leafCount'],'actual':True,'cameraDistanceM':float(c.location.length),'headingIndex':j});print('1452 actual isolated',style,j,flush=True)
 bpy.data.objects.remove(ob,do_unlink=True)
(o/'actual-isolated-1452-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual isolated physical geometry with bounded generic green leaf materials, same light/camera. Not a matched Shanghai source or selected route model.'},indent=2))
