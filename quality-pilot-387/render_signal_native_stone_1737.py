"""Actual localized upper-walk material candidate from eight source-only
native stone interiors, approximate observed field geometry and physical
roughness/bump. Keep entire existing terrain and walking surface unchanged."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-upper-paving-material-1735';T=A/'owner-paving-material-private';O=J/'signal-native-stone-render-1737';O.mkdir(exist_ok=True)
s=bpy.context.scene;cam=s.camera;obj=bpy.data.objects['1656 upper path scoped to fitted landward edge'];meta=json.load(open(A/'owner-material-public-metadata.json'));fr=meta['worldFrame'];bands=json.load(open(A/'stripe-measure-public.json'))['stripeRows'];o=np.array(fr['originXZ']);a=np.array(fr['alongSouthAxisXZ']);c=np.array(fr['crossRiverAxisXZ']);phase=fr['slabPhaseLocalM'];slab=[.60,1.20];gap=.009
g=bpy.data.node_groups.new('1737 local native granite material and measured band mask','ShaderNodeTree');g.interface.new_socket(name='Surface',in_out='OUTPUT',socket_type='NodeSocketShader');g.interface.new_socket(name='Scope',in_out='OUTPUT',socket_type='NodeSocketFloat');n=g.nodes;l=g.links
out=n.new('NodeGroupOutput');geom=n.new('ShaderNodeNewGeometry')
def setv(socket,x):
 if isinstance(x,(int,float)):socket.default_value=x
 else:l.new(x,socket)
def mathn(op,x,y=None):
 k=n.new('ShaderNodeMath');k.operation=op;setv(k.inputs[0],x)
 if y is not None:setv(k.inputs[1],y)
 return k.outputs[0]
def vec(x,y,z=0.):
 k=n.new('ShaderNodeCombineXYZ');setv(k.inputs[0],x);setv(k.inputs[1],y);setv(k.inputs[2],z);return k.outputs[0]
def dot(v):
 k=n.new('ShaderNodeVectorMath');k.operation='DOT_PRODUCT';l.new(geom.outputs['Position'],k.inputs[0]);k.inputs[1].default_value=(v[0],-v[1],0);return mathn('SUBTRACT',k.outputs['Value'],float(o@v))
S=dot(a);C=dot(c)
def clamp(x):return mathn('MINIMUM',mathn('MAXIMUM',x,0.),1.)
def edge_scope(x,lo,hi,fade):return clamp(mathn('DIVIDE',mathn('MINIMUM',mathn('SUBTRACT',x,lo),mathn('SUBTRACT',hi,x)),fade))
scope=mathn('MULTIPLY',edge_scope(S,-10.7,24.7,.85),edge_scope(C,-10.,5.,.8));l.new(scope,out.inputs['Scope'])
uv0=mathn('DIVIDE',mathn('SUBTRACT',S,phase[0]),slab[0]);uv1=mathn('DIVIDE',mathn('SUBTRACT',C,phase[1]),slab[1]);fs=mathn('FRACT',uv0);ft=mathn('FRACT',uv1)
floor0=mathn('FLOOR',uv0);floor1=mathn('FLOOR',uv1)
rnd=n.new('ShaderNodeTexWhiteNoise');rnd.noise_dimensions='3D';l.new(vec(floor0,floor1,1737),rnd.inputs['Vector']);rv=rnd.outputs['Value']
rv=n.new('ShaderNodeTexWhiteNoise');rv.noise_dimensions='3D';l.new(vec(floor0,floor1,1738),rv.inputs['Vector']);flip=mathn('GREATER_THAN',rv.outputs['Value'],.5)
# dark transverse stripes based on source-measured seven local centre and widths.
dark=None
for b in bands:
 slope=np.tan(np.deg2rad(b['orientationRelativeToTransverseDeg'] or 0.));center=mathn('ADD',b['centerStationM_atCrossOffsetMinus6'],mathn('MULTIPLY',mathn('ADD',C,6.),slope))
 hit=mathn('LESS_THAN',mathn('ABSOLUTE',mathn('SUBTRACT',S,center)),b['widthMedianM']/2)
 dark=hit if dark is None else mathn('MAXIMUM',dark,hit)
lightidx=mathn('FLOOR',mathn('MULTIPLY',rnd.outputs['Value'],6.));darkidx=mathn('ADD',6.,mathn('FLOOR',mathn('MULTIPLY',rnd.outputs['Value'],2.)))
idx=mathn('ADD',mathn('MULTIPLY',lightidx,mathn('SUBTRACT',1.,dark)),mathn('MULTIPLY',darkidx,dark))
def doflip(x):return mathn('ADD',mathn('MULTIPLY',x,mathn('SUBTRACT',1.,flip)),mathn('MULTIPLY',mathn('SUBTRACT',1.,x),flip))
s1=mathn('ADD',.01,mathn('MULTIPLY',.98,doflip(fs)));t1=mathn('ADD',.01,mathn('MULTIPLY',.98,doflip(ft)))
U=mathn('DIVIDE',mathn('ADD',mathn('MODULO',idx,4.),s1),4.);V=mathn('DIVIDE',mathn('ADD',mathn('FLOOR',mathn('DIVIDE',idx,4.)),t1),2.);UV=vec(U,V,0.)
def tex(suffix,colorspace):
 node=n.new('ShaderNodeTexImage');image=bpy.data.images.load(str(T/f'1737-stone-{suffix}-atlas-private.png'),check_existing=True);image.colorspace_settings.name=colorspace;node.image=image;node.interpolation='Linear';node.extension='EXTEND';l.new(UV,node.inputs['Vector']);return node.outputs['Color']
base=tex('basecolor','sRGB');rough=tex('roughness','Non-Color');h=tex('height','Non-Color')
dist=mathn('MINIMUM',mathn('MULTIPLY',mathn('MINIMUM',fs,mathn('SUBTRACT',1.,fs)),slab[0]),mathn('MULTIPLY',mathn('MINIMUM',ft,mathn('SUBTRACT',1.,ft)),slab[1]))
grout=mathn('LESS_THAN',dist,gap/2)
color=n.new('ShaderNodeMixRGB');color.blend_type='MIX';l.new(grout,color.inputs[0]);l.new(base,color.inputs[1]);color.inputs[2].default_value=(.07,.075,.07,1.)
edge=clamp(mathn('DIVIDE',mathn('SUBTRACT',dist,gap/2),.0015))
height=mathn('MULTIPLY',edge,mathn('ADD',.002,mathn('MULTIPLY',h,.00125)))
bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=1.;bump.inputs['Strength'].default_value=.65;l.new(height,bump.inputs['Height'])
p=n.new('ShaderNodeBsdfPrincipled');l.new(color.outputs[0],p.inputs['Base Color']);l.new(mathn('ADD',mathn('MULTIPLY',rough,mathn('SUBTRACT',1.,grout)),mathn('MULTIPLY',grout,.9)),p.inputs['Roughness']);l.new(bump.outputs[0],p.inputs['Normal']);l.new(p.outputs['BSDF'],out.inputs['Surface'])
old=[m for m in obj.data.materials];assert old
if obj.data.users>1:obj.data=obj.data.copy()
new=[]
for m in old:
 assert m and m.use_nodes,m.name
 mm=m.copy();mm.name=f'1737 native local stone on {m.name}';nn=mm.node_tree.nodes;ll=mm.node_tree.links
 oo=next(x for x in nn if x.type=='OUTPUT_MATERIAL' and x.is_active_output);prior=oo.inputs['Surface'].links[0].from_socket
 gn=nn.new('ShaderNodeGroup');gn.node_tree=g;mix=nn.new('ShaderNodeMixShader');ll.new(gn.outputs['Scope'],mix.inputs[0]);ll.new(prior,mix.inputs[1]);ll.new(gn.outputs['Surface'],mix.inputs[2]);ll.new(mix.outputs[0],oo.inputs['Surface']);new.append(mm)
rep={'limits':'Local source-only approximate stone appearance under actual physical lighting. Individual source material interiors, no full photo projection; relief and albedo/roughness inferred. Band phase/width approximate, one reserved geometric band differs 1.15m. 9mm optical grout, inferred 1.5mm bevel/2mm recess simulated by bump, not collision geometry. Preserve old material outside measured local scope with smooth blend.','scopeLocalM':[-10.7,24.7,-10.,5.],'oldMaterialNames':[m.name for m in old],'newMaterialNames':[m.name for m in new],'meshVertices':len(obj.data.vertices),'meshFaces':len(obj.data.polygons),'actualViews':[]}
def setmat(active):
 for i,m in enumerate(new if active else old):obj.data.materials[i]=m
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def local(s0,t0,y):x,z=o+s0*a+t0*c;return [x,y,z]
def look(C,T,W=900,H=650,F=600):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*F/W;s.render.resolution_x=W;s.render.resolution_y=H
def render(label,active):
 setmat(active);s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'native-stone-render-public.json').write_text(json.dumps(rep,indent=2))
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');Cs=D['C']
for i in [69,70]:
 look(Cs[i],local(19.,-4.8,-2.8));render(f'reserve{i}-baseline',False);render(f'reserve{i}-candidate',True)
# Walking-height camera: exact actual top support must be upper path.
dg=bpy.context.evaluated_depsgraph_get();found=[]
for s0 in [5.,15.]:
 for t0 in [-4.6,-4.2,-5.,-3.7,-2.8,-1.]:
  x,_,z=local(s0,t0,0);hit,p,normal,idx0,ob,mat=s.ray_cast(dg,w([x,3,z]),Vector((0,0,-1)),distance=10)
  if hit and ob.name==obj.name:
   C0=[x,float(p.z)+1.65,z];T0=local(s0+12,t0,float(p.z)+.9);found.append({'local':[s0,t0],'C':C0,'T':T0,'ground':float(p.z)});look(C0,T0,900,600,520);render(f'walk{len(found)}-baseline',False);render(f'walk{len(found)}-candidate',True);break
rep['walkingPositions']=found;assert len(found)==2
setmat(True);(O/'native-stone-render-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-native-stone-candidate-1737.blend'))
