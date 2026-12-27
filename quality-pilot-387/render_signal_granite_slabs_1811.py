"""Physically shaded material test on unchanged 58m selected connected deck.
Native isolated granite patches, measured slab orientation, source stripe locations.
Compare exact baseline and candidate at two heldout capture cameras and human eye height.
"""
import bpy,json,numpy as np,time,hashlib
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-granite-slab-library-1810';O=J/'signal-granite-slab-render-1811';O.mkdir(exist_ok=True)
data=json.load(open(A/'slab-library-public.json'));stripe=json.load(open(J/'signal-connected-parapet-1783/connected-paving-bands-public.json'))['candidateBands'];cams={q['row']:q for q in json.load(open(J/'signal-south-parapet-views-1769/parapet-camera-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(J/'signal-south-parapet-next-1773/parapet-camera-public.json'))['views']if q['row']>=81});res=[79,85];crop=[0,490,1100,830];s=bpy.context.scene;c=s.camera;ob=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];bpy.context.view_layer.update()
def hashgeo():
 v=np.asarray([tuple(ob.matrix_world@q.co)for q in ob.data.vertices],dtype='<f4');f=np.asarray([j for p in ob.data.polygons for j in p.vertices],dtype='<i4');return hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
rep={'limits':'Physically shaded native granite stone sample library, correct observed slab orientation and separate mortar/bevel microgeometry. Geometry and navigation unchanged. Source appearance normalized to approximate reflectance; independent reserve photos not used in texture extraction. No source photo emission.','oldGeometrySHA256':hashgeo(),'localReserves':res,'cropXYXY':crop,'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=22;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(i):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def eye(xz,heading,up=.8):
 inv=ob.matrix_world.inverted();ok,p,n,ix=ob.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok,(xz, 'no deck surface');ground=float((ob.matrix_world@p).z);p=np.array([xz[0],ground+1.65,xz[1]]);q=p+np.array([heading[0]*25,up,heading[1]*25]);c.location=w(p);c.rotation_euler=(w(q)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050;return p.tolist()
def render(lab):
 s.render.filepath=str(O/(lab+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-t});(O/'granite-render-public.json').write_text(json.dumps(rep,indent=2))
for i in res:
 if not (O/f'{i}-baseline.png').exists():look(i);render(f'{i}-baseline')
 else:rep['actualViews'].append({'label':f'{i}-baseline','reusedExactCP897':True})
rep['eyeCameraXYZ']=eye([242.58,581.85],[-1,.32]);s.cycles.samples=32;s.cycles.adaptive_threshold=.10
if not (O/'eye-baseline.png').exists():render('eye-baseline')
else:rep['actualViews'].append({'label':'eye-baseline','reusedExactCP897':True})
# Keep original material as fallback; add world-metric UV without moving any geometry.
old=ob.data.materials[0];assert old.name=='1792 continuous measured pattern stone'
V=np.array([tuple(ob.matrix_world@v.co)for v in ob.data.vertices])[:,[0,2,1]];V[:,2]*=-1;V=V.reshape(123,25,3);st=np.r_[0,np.cumsum(np.linalg.norm(np.diff(V[:,0,[0,2]],axis=0),axis=1))];width=np.linalg.norm(V[:,-1,[0,2]]-V[:,0,[0,2]],axis=1)
uv=ob.data.uv_layers.new(name='1811 slab metric coordinates');vals=[]
for loop in ob.data.loops:
 i,j=divmod(loop.vertex_index,25);vals.extend([st[i],width[i]*j/24])
uv.data.foreach_set('uv',np.asarray(vals,np.float32))
m=bpy.data.materials.new('1811 native granite slab material');m.use_nodes=True;N=m.node_tree.nodes;L=m.node_tree.links;N.clear();b=N.new('ShaderNodeBsdfPrincipled');b.inputs['Metallic'].default_value=0;b.inputs['Specular IOR Level'].default_value=.24;out=N.new('ShaderNodeOutputMaterial');L.new(b.outputs[0],out.inputs['Surface'])
def math(op,a=None,b=None):
 n=N.new('ShaderNodeMath');n.operation=op
 for i,v in enumerate([a,b]):
  if v is None:continue
  if isinstance(v,(int,float)):n.inputs[i].default_value=float(v)
  else:L.new(v,n.inputs[i])
 return n.outputs[0]
def comb(x,y,z=0):
 n=N.new('ShaderNodeCombineXYZ')
 for i,q in enumerate([x,y,z]):
  if isinstance(q,(float,int)):n.inputs[i].default_value=float(q)
  else:L.new(q,n.inputs[i])
 return n.outputs[0]
def sepUV(name):
 n=N.new('ShaderNodeUVMap');n.uv_map=name;q=N.new('ShaderNodeSeparateXYZ');L.new(n.outputs[0],q.inputs[0]);return q.outputs['X'],q.outputs['Y']
def mix(a,b,f,mode='MIX'):
 n=N.new('ShaderNodeMixRGB');n.blend_type=mode;L.new(f,n.inputs[0])if not isinstance(f,(int,float))else setattr(n.inputs[0],'default_value',f)
 for i,x in enumerate([a,b],1):
  if isinstance(x,(tuple,list)):n.inputs[i].default_value=x
  else:L.new(x,n.inputs[i])
 return n.outputs[0]
def tex(path,uv,color=True):
 n=N.new('ShaderNodeTexImage');n.image=bpy.data.images.load(str(A/path));n.image.colorspace_settings.name='sRGB'if color else'Non-Color';n.image.pack();n.extension='EXTEND';n.interpolation='Linear';L.new(uv,n.inputs['Vector']);return n.outputs['Color']
def gray(x):
 n=N.new('ShaderNodeRGBToBW');L.new(x,n.inputs[0]);return n.outputs[0]
sx,sy=sepUV('1811 slab metric coordinates');zc,ac=sepUV('continuous physical wall coordinates');zz=math('ADD',float(V[0,0,2]),math('MULTIPLY',zc,float(V[-1,0,2]-V[0,0,2])));ac=math('MULTIPLY',ac,20)
u=math('DIVIDE',sx,.61);v=math('DIVIDE',sy,1.2);ix=math('FLOOR',u);iy=math('FLOOR',v);fu=math('FRACT',u);fv=math('FRACT',v)
wn=N.new('ShaderNodeTexWhiteNoise');wn.noise_dimensions='3D';L.new(comb(ix,iy,7.2),wn.inputs['Vector']);idx=math('MINIMUM',15,math('FLOOR',math('MULTIPLY',wn.outputs['Value'],16)));col=math('FLOORED_MODULO',idx,4);row=math('FLOOR',math('DIVIDE',idx,4));row=math('SUBTRACT',3,row)
# Mirror selected tiles independently to reduce repetition without changing slab dimensions.
flip=N.new('ShaderNodeTexWhiteNoise');flip.noise_dimensions='3D';L.new(comb(ix,iy,19.7),flip.inputs['Vector']);flip01=math('GREATER_THAN',flip.outputs['Value'],.5);fu0=math('ADD',math('MULTIPLY',fu,math('SUBTRACT',1,flip01)),math('MULTIPLY',math('SUBTRACT',1,fu),flip01))
W,H=data['atlasPixels'];tw,th=data['tilePixels'];pad=data['tilePadPixels'];cw,ch=tw+2*pad,th+2*pad
texU=math('DIVIDE',math('ADD',math('ADD',math('MULTIPLY',col,cw),pad+.5),math('MULTIPLY',fu0,tw-1)),W)
texV=math('DIVIDE',math('ADD',math('ADD',math('MULTIPLY',row,ch),pad+.5),math('MULTIPLY',fv,th-1)),H)
uvA=comb(texU,texV)
# Existing eight source-derived dark bands retained exactly in original wall-aligned coordinates.
bands=[]
for q in stripe:
 center=math('ADD',float(q['zAtWall']),math('MULTIPLY',ac,float(q['dzPerAcrossM'])));diff=math('ABSOLUTE',math('SUBTRACT',zz,center));bands.append(math('LESS_THAN',diff,.39))
band=bands[0]
for q in bands[1:]:band=math('MAXIMUM',band,q)
light=tex('light-slabs-albedo-private.png',uvA);dark=tex('dark-slabs-albedo-private.png',uvA);albedo=mix(light,dark,band)
# Actual slab mottling plus subtle physically generated mineral granularity; never convert baked shadows to emission.
g=N.new('ShaderNodeNewGeometry');fine=N.new('ShaderNodeTexNoise');fine.noise_dimensions='3D';fine.inputs['Scale'].default_value=230;fine.inputs['Detail'].default_value=2.2;fine.inputs['Roughness'].default_value=.72;L.new(g.outputs['Position'],fine.inputs['Vector'])
ramp=N.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.18;ramp.color_ramp.elements[0].color=(.54,.52,.49,1);ramp.color_ramp.elements[1].position=.82;ramp.color_ramp.elements[1].color=(1.20,1.21,1.23,1);L.new(fine.outputs['Fac'],ramp.inputs[0]);albedo=mix(albedo,ramp.outputs['Color'],.25,'MULTIPLY')
# Correct real orientation of 0.61m length x 1.20m cross width, weathered slight mortar groove.
du=math('MULTIPLY',math('MINIMUM',fu,math('SUBTRACT',1,fu)),.61);dv=math('MULTIPLY',math('MINIMUM',fv,math('SUBTRACT',1,fv)),1.2);seam=math('MINIMUM',du,dv)
edge=N.new('ShaderNodeMapRange');edge.clamp=True;edge.interpolation_type='SMOOTHERSTEP';edge.inputs['From Min'].default_value=.002;edge.inputs['From Max'].default_value=.013;edge.inputs['To Min'].default_value=1;edge.inputs['To Max'].default_value=0;L.new(seam,edge.inputs[0]);groove=edge.outputs['Result'];grout=mix(albedo,(.115,.118,.112,1),groove);L.new(grout,b.inputs['Base Color'])
rough=mix(tex('light-slabs-rough-private.png',uvA,False),tex('dark-slabs-rough-private.png',uvA,False),band);L.new(gray(rough),b.inputs['Roughness'])
h=mix(tex('light-slabs-microheight-private.png',uvA,False),tex('dark-slabs-microheight-private.png',uvA,False),band);B1=N.new('ShaderNodeBump');B1.inputs['Strength'].default_value=.24;B1.inputs['Distance'].default_value=.0025;L.new(gray(h),B1.inputs['Height']);B2=N.new('ShaderNodeBump');B2.inputs['Strength'].default_value=.30;B2.inputs['Distance'].default_value=.0015;L.new(fine.outputs['Fac'],B2.inputs['Height']);L.new(B1.outputs[0],B2.inputs['Normal']);B3=N.new('ShaderNodeBump');B3.inputs['Strength'].default_value=.55;B3.inputs['Distance'].default_value=.003;L.new(math('SUBTRACT',1,groove),B3.inputs['Height']);L.new(B2.outputs[0],B3.inputs['Normal']);L.new(B3.outputs[0],b.inputs['Normal'])
# Keep old material datablock in saved file for reversal.
old.use_fake_user=True;ob.data.materials[0]=m;rep['newGeometrySHA256']=hashgeo();assert rep['newGeometrySHA256']==rep['oldGeometrySHA256'];rep['material']='1811 native granite slab material';rep['slabM']=[.61,1.2];rep['distinctLightStonePatches']=16;rep['distinctDarkStonePatches']=8
s.cycles.samples=24;s.cycles.adaptive_threshold=.12
for i in res:look(i);render(f'{i}-candidate')
eye([242.58,581.85],[-1,.32]);s.cycles.samples=32;s.cycles.adaptive_threshold=.10;render('eye-candidate')
rep['translatedEyeCameraXYZ']=eye([249.0,588.5],[.94,-.16]);render('river-eye-candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-granite-slabs-1811.blend'))
