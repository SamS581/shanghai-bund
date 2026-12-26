"""Physically supported measured stone piers/lanterns; optional inferred night lighting.
Geometry captures and source material labels checked independently; no new navigation."""
import bpy,json,time,numpy as np,math
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';P=J/'signal-near-lantern-piers-candidate-1711';L=J/'signal-night-near-lantern-candidate-1708';O=J/'signal-lantern-render-1712';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera
p=json.load(open(P/'pier-candidates-public.json'));l=json.load(open(L/'lantern-candidates-public.json'));rep={'limits':'Independent measured pier/lantern axis, approximate authored materials and visually estimated lighting output. Actual photo light ratios inform visual light range, not photometric calibration. All original scene context retained. No navigation/route edits.','cameras':[],'fixtures':[],'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def material(row,stone=False):
 m=bpy.data.materials.new('1712 '+row['name']);m.use_nodes=True;N=m.node_tree.nodes;Q=m.node_tree.links;b=next(n for n in N if n.type=='BSDF_PRINCIPLED');rgb=row['baseColor'];b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=row['roughness'];b.inputs['Metallic'].default_value=row['metallic']
 if stone:
  geo=N.new('ShaderNodeNewGeometry');tex=N.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=95;tex.inputs['Detail'].default_value=2.5;Q.new(geo.outputs['Position'],tex.inputs['Vector']);r=N.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(*(np.array(rgb)*.72),1);r.color_ramp.elements[1].color=(*(np.array(rgb)*1.16),1);Q.new(tex.outputs['Fac'],r.inputs[0]);Q.new(r.outputs['Color'],b.inputs['Base Color']);bump=N.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.5;bump.inputs['Distance'].default_value=.0010;Q.new(tex.outputs['Fac'],bump.inputs['Height']);Q.new(bump.outputs['Normal'],b.inputs['Normal'])
 return m,b
stone=[material(x,True)[0] for x in json.load(open(P/'materials-public.json'))['materials']];lamp_pairs=[material(x)for x in json.load(open(L/'materials-public.json'))['materials']];lamp=[m for m,b in lamp_pairs];shade=lamp_pairs[3][1];shade.inputs['Emission Color'].default_value=(1.,.94,.72,1);shade.inputs['Emission Strength'].default_value=0.
objs=[];lights=[]
def import_mesh(name,path,mats,mask=None):
 a=np.load(path);v=a['V'];f=a['F'];mi=a['M'];uv=a['UV'];sel=np.full(len(f),True) if mask is None else mask(mi);f=f[sel];mi=mi[sel];uv=uv[sel];mesh=bpy.data.meshes.new(name);mesh.from_pydata([(float(x),-float(z),float(y))for x,y,z in v],[],f.tolist());mesh.update();ob=bpy.data.objects.new(name,mesh);s.collection.objects.link(ob)
 for m in mats:mesh.materials.append(m)
 ul=mesh.uv_layers.new(name='physical metre coordinates')
 for pp,k,t in zip(mesh.polygons,mi,uv):
  pp.material_index=int(k)
  for j,x in zip(pp.loop_indices,t):ul.data[j].uv=x
 objs.append(ob);return ob
# Ray checks before installing new candidate geometry. Use actual walking-height near two measured piers.
dg=bpy.context.evaluated_depsgraph_get();feet=[np.array(l['landmarks'][t]['footXYZ'])for t in 'AB'];axis=feet[1]-feet[0];axis[1]=0;axis/=np.linalg.norm(axis);west=np.array([-axis[2],0,axis[0]])
def ground(xz):
 hit,point,n,ix,ob,m=s.ray_cast(dg,w([xz[0],7,xz[2]]),Vector((0,0,-1)),distance=20)
 if not hit:return None,None
 return float(point.z),ob.name
cams=[]
for name,center,T in [('nearA',feet[0]+west*4.1-axis*2.2,feet[0]+axis*4.5),('nearB',feet[1]+west*4.0+axis*2.4,feet[1]-axis*4.2),('translated',feet[1]+west*5.2-axis*1.9,feet[1]+axis*4.8)]:
 chosen=None
 for dw,da in [(0,0),(.5,0),(-.5,0),(1.,0),(0,1.),(0,-1.),(1.5,0),(-1.,0),(2.,0),(0,2.),(0,-2.)]:
  cc=center+west*dw+axis*da;y,o=ground(cc)
  if y is not None and any(k in o.lower() for k in ('path','pavement','paving','promenade','landing')):
   chosen=(cc,y,o);break
 assert chosen is not None,(name,center.tolist())
 C,y,o=chosen;C[1]=y+1.65;tar=T.copy();tar[1]=y+1.8
 cams.append((name,C,tar));rep['cameras'].append({'label':name,'xyz':C.tolist(),'target':tar.tolist(),'eyeHeightM':1.65,'groundObject':o})
old_ground=[ground(f) for f in feet]
for ch,foot in zip('AB',feet):
 d=l['landmarks'][ch];pier=import_mesh('1712 measured '+ch+' bounded stone pier',P/p[ch]['mesh'],stone)
 la=L/d['mesh']['file'];ob=import_mesh('1712 measured '+ch+' dark lantern frame',la,lamp,lambda x:x!=3)
 glass=import_mesh('1712 measured '+ch+' opal shade',la,lamp,lambda x:x==3);glass.visible_shadow=False
 # Non-shadowing diffusing opal shade permits the head-centred emitter; explicitly approximate.
 lightdata=bpy.data.lights.new('1712 inferred '+ch+' local luminaire','SPOT');lightdata.energy=0;lightdata.color=(1,.89,.72);lightdata.spot_size=math.radians(115);lightdata.spot_blend=.32;lightdata.shadow_soft_size=.12
 light=bpy.data.objects.new(lightdata.name,lightdata);s.collection.objects.link(light);light.location=w(d['lightPositionXYZ']);light.rotation_euler=w([-.268858,-.947416,.173548]).to_track_quat('-Z','Y').to_euler();light.hide_render=True;lights.append(light)
 gy,go=old_ground[0 if ch=="A" else 1];rep['fixtures'].append({'name':ch,'footXYZ':foot.tolist(),'originalGroundY':gy,'originalGroundObject':go,'capY':p[ch]['topY'],'baseY':p[ch]['bottomY'],'originalGroundMinusBaseM':gy-p[ch]['bottomY'],'plateOverlapM':p[ch]['topY']-foot[1]+.036,'physicalShadeRadiusM':d['shadePhysicalRadiusM'],'inferredLightPositionXYZ':d['lightPositionXYZ']})
# Ensure support ray intersects the newly fitted cap if inspecting at the lamp foot:
for ob in objs:ob.hide_render=False
bpy.context.view_layer.update()
rep['meshCount']=len(objs);rep['lightCount']=len(lights)
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=14;s.cycles.adaptive_threshold=.13;s.render.use_persistent_data=False
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False
cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=800;s.render.resolution_y=533
def setup(C,T):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler()
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'lantern-render-public.json').write_text(json.dumps(rep,indent=2))
def state(geo,power):
 for ob in objs:ob.hide_render=not geo
 for ob in lights:ob.hide_render=power<=0;ob.data.energy=power
 shade.inputs['Emission Strength'].default_value=0 if power<=0 else 2.5*power/260.
# Two same-camera baselines, physical unlit, two power variants, and translated walking.
for name,C,T in cams[:2]:
 setup(C,T);state(False,0);render(name+'-baseline')
setup(cams[0][1],cams[0][2]);state(True,0);render('nearA-geometry')
state(True,140);render('nearA-140W-inferred')
state(True,320);render('nearA-320W-inferred')
setup(cams[1][1],cams[1][2]);render('nearB-320W-inferred')
setup(cams[2][1],cams[2][2]);render('translated-320W-inferred')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-unified-night-lantern-candidate-1712.blend'))
