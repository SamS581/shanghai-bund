"""Four-anchor calibrated source radiance on restored physical Bund Center, Union and Waldorf. Per-landmark polygons and nearest model depth gate static upper facade colors. Unsupported surfaces retain physical materials. Preview candidate only.
"""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-landmark-photographic-1687';S=J/'signal-west-native-facade-1674';s=bpy.context.scene;cam=s.camera
def mathf(n,l,op,a,b=None):
 q=n.new('ShaderNodeMath');q.operation=op
 if hasattr(a,'bl_idname'):l.new(a,q.inputs[0])
 else:q.inputs[0].default_value=a
 if b is not None:
  if hasattr(b,'bl_idname'):l.new(b,q.inputs[1])
  else:q.inputs[1].default_value=b
 return q.outputs[0]
def group_out(name):
 G=bpy.data.node_groups.new(name,'ShaderNodeTree');G.interface.new_socket(name='Color',in_out='OUTPUT',socket_type='NodeSocketColor');G.interface.new_socket(name='Weight',in_out='OUTPUT',socket_type='NodeSocketFloat');return G
groups={};meta={}
for i in(63,65,67,69):
 D=next(q for q in json.load(open(O/'landmark-export-public.json'))['views']if q['camera']==i);meta[i]=D;c=np.array(D['cameraWorldBlender']);basis=np.array(D['cameraBasisBlender'])
 G=group_out(f'1687 west source{i} depth-gated landmark architecture');G.interface.new_socket(name='Landmark ID',in_out='INPUT',socket_type='NodeSocketFloat');n=G.nodes;l=G.links;o=n.new('NodeGroupOutput');inp=n.new('NodeGroupInput');g=n.new('ShaderNodeNewGeometry');sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';sub.inputs[1].default_value=c;l.new(g.outputs['Position'],sub.inputs[0])
 dots=[]
 for k in range(3):
  q=n.new('ShaderNodeVectorMath');q.operation='DOT_PRODUCT';q.inputs[1].default_value=basis[:,k];l.new(sub.outputs['Vector'],q.inputs[0]);dots.append(q.outputs['Value'])
 def m(op,a,b=None):return mathf(n,l,op,a,b)
 def addscale(x,scale,offset):return m('ADD',m('MULTIPLY',x,scale),offset)
 u=addscale(m('DIVIDE',dots[0],dots[2]),2/3,.5);v=addscale(m('DIVIDE',dots[1],dots[2]),1.,.5);uv=n.new('ShaderNodeCombineXYZ');l.new(u,uv.inputs['X']);l.new(v,uv.inputs['Y'])
 pic=n.new('ShaderNodeTexImage');pic.name=f'1687 actual source{i} conservative architecture';pic.image=bpy.data.images.load(str(S/f'source{i}-west-architecture-alpha-private.png'),check_existing=True);pic.image.alpha_mode='STRAIGHT';pic.extension='CLIP';pic.interpolation='Linear';l.new(uv.outputs[0],pic.inputs['Vector'])
 dep=n.new('ShaderNodeTexImage');dep.name=f'1687 source{i} 1024m normalized axial model depth';dep.image=bpy.data.images.load(str(O/f'source{i}-landmark-depth-private.png'),check_existing=True);dep.image.colorspace_settings.name='Non-Color';dep.interpolation='Closest';dep.extension='CLIP';l.new(uv.outputs[0],dep.inputs['Vector'])
 sep=n.new('ShaderNodeSeparateColor');l.new(dep.outputs['Color'],sep.inputs[0]);zmap=m('MULTIPLY',sep.outputs[0],1024.)
 err=m('ABSOLUTE',m('SUBTRACT',zmap,dots[2]));tol=addscale(dots[2],.007,.4);soft=m('MAXIMUM',m('SUBTRACT',1.,m('DIVIDE',err,tol)),0.)
 mask=n.new('ShaderNodeTexImage');mask.image=bpy.data.images.load(str(O/f'source{i}-landmark-mask-private.png'),check_existing=True);mask.image.colorspace_settings.name='Non-Color';mask.extension='CLIP';l.new(uv.outputs[0],mask.inputs['Vector']);ms=n.new('ShaderNodeSeparateColor');l.new(mask.outputs['Color'],ms.inputs[0])
 ident=inp.outputs['Landmark ID'];lm=None
 for j in range(3):
  sel=m('LESS_THAN',m('ABSOLUTE',m('SUBTRACT',ident,float(j))),.1);v=m('MULTIPLY',sel,ms.outputs[j]);lm=v if lm is None else m('ADD',lm,v)
 weight=m('MULTIPLY',m('MULTIPLY',m('MULTIPLY',lm,soft),m('GREATER_THAN',dots[2],1.)),.94)
 l.new(pic.outputs['Color'],o.inputs['Color']);l.new(weight,o.inputs['Weight']);groups[i]=G
G=group_out('1687 local west landmark four-anchor physically gated');G.interface.new_socket(name='Landmark ID',in_out='INPUT',socket_type='NodeSocketFloat');n=G.nodes;l=G.links;o=n.new('NodeGroupOutput');inp=n.new('NodeGroupInput');pos=n.new('ShaderNodeCombineXYZ');pos.name='Actual camera world position'
for i,key in enumerate(('LOC_X','LOC_Y','LOC_Z')):
 d=pos.inputs[i].driver_add('default_value').driver;d.type='AVERAGE';v=d.variables.new();v.type='TRANSFORMS';v.name='position';v.targets[0].id=cam;v.targets[0].transform_type=key;v.targets[0].transform_space='WORLD_SPACE'
xy=n.new('ShaderNodeVectorMath');xy.operation='MULTIPLY';xy.inputs[1].default_value=(1,1,0);l.new(pos.outputs[0],xy.inputs[0])
def m(op,a,b=None):return mathf(n,l,op,a,b)
def vv(op,a,b):
 q=n.new('ShaderNodeVectorMath');q.operation=op;l.new(a,q.inputs[0]);l.new(b,q.inputs['Scale']if op=='SCALE'else q.inputs[1]);return q.outputs[0]
ds={};child={}
for i in(63,65,67,69):
 t=n.new('ShaderNodeGroup');t.node_tree=groups[i];child[i]=t;l.new(inp.outputs['Landmark ID'],t.inputs['Landmark ID'])
 d=n.new('ShaderNodeVectorMath');d.operation='DISTANCE';l.new(xy.outputs[0],d.inputs[0]);c=np.array(meta[i]['cameraWorldBlender']);c[2]=0;d.inputs[1].default_value=c;ds[i]=m('MULTIPLY',d.outputs['Value'],d.outputs['Value'])
mind=m('MINIMUM',m('MINIMUM',ds[63],ds[65]),m('MINIMUM',ds[67],ds[69]));sp=None;sw=None;sc=None
for i in(63,65,67,69):
 pref=m('POWER',math.e,m('MULTIPLY',m('SUBTRACT',ds[i],mind),-1/(2*7.0**2)));w=m('MULTIPLY',pref,child[i].outputs['Weight']);weighted=vv('SCALE',child[i].outputs['Color'],w)
 sp=pref if sp is None else m('ADD',sp,pref);sw=w if sw is None else m('ADD',sw,w);sc=weighted if sc is None else vv('ADD',sc,weighted)
color=vv('SCALE',sc,m('DIVIDE',1.,m('MAXIMUM',sw,.00001)));weight=m('DIVIDE',sw,m('MAXIMUM',sp,.00001))
fade=m('MAXIMUM',m('SUBTRACT',1.,m('DIVIDE',m('MAXIMUM',m('SUBTRACT',mind,400),0.),1200.)),0.);l.new(color,o.inputs['Color']);l.new(m('MULTIPLY',weight,fade),o.inputs['Weight'])
obs=[o for o in s.objects if o.type=='MESH' and not o.hide_render and o.name.startswith(('873 ','921 Union','921 Waldorf'))];cache={}
for ob in obs:
 ident=0 if ob.name.startswith('873 ') else 1 if ob.name.startswith('921 Union') else 2
 for i,mat in enumerate(ob.data.materials):
  if not mat or not mat.use_nodes:continue
  key=(mat.name,ident)
  if key not in cache:
   new=mat.copy();new.name='1687 landmark '+mat.name;nn=new.node_tree.nodes;ll=new.node_tree.links;out=next((x for x in nn if x.bl_idname=='ShaderNodeOutputMaterial' and x.is_active_output),None)
   if not out or not out.inputs['Surface'].is_linked:continue
   old=out.inputs['Surface'].links[0].from_socket;ll.remove(out.inputs['Surface'].links[0]);q=nn.new('ShaderNodeGroup');q.node_tree=G;q.inputs['Landmark ID'].default_value=ident;em=nn.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.0
   ll.new(q.outputs['Color'],em.inputs['Color']);mix=nn.new('ShaderNodeMixShader');ll.new(q.outputs['Weight'],mix.inputs[0]);ll.new(old,mix.inputs[1]);ll.new(em.outputs[0],mix.inputs[2]);ll.new(mix.outputs[0],out.inputs['Surface']);new.cycles.emission_sampling='NONE';cache[key]=new
  ob.data.materials[i]=cache[key]
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array([-25.,-2.,5.])
def world(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=56;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24;s.cycles.use_denoising=False;s.cycles.samples=6;s.cycles.adaptive_threshold=.14;s.render.use_persistent_data=True
rows=[];report={'fitCameras':[63,65,67,69],'candidateReserveCameras':[62,70],'modifiedPhysicalMaterials':len(cache),'unchangedTriangles':sum(len(ob.data.polygons)for ob in obs),'projectedPhysicalObjects':[ob.name for ob in obs],'depthToleranceM':'0.4+0.007*axialM','limits':'Model geometry remains explicitly physical. Photo-radiance is depth/semantic gated and camera-weighted. Rendered architecture is not a precise structural survey; uncovered surfaces use older generic material. Candidate-reserve is specific to this texture fit, not full-photo prior holdout.'}
for label,c in [('source65',C[65]),('source62',C[62]),('source70',C[70]),('walk',c0)]:
 cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();actual=[float(pos.inputs[j].default_value)for j in range(3)];s.render.filepath=str(O/(label+'-landmark-textured.png'));st=time.time();bpy.ops.render.render(write_still=True);rows.append({'view':label,'seconds':time.time()-st,'driverErrorM':float(np.linalg.norm(np.array(actual)-np.array(cam.location)))})
 report['views']=rows;(O/'landmark-texture-render-public.json').write_text(json.dumps(report,indent=2))
s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-landmark-texture-1687.blend'))
