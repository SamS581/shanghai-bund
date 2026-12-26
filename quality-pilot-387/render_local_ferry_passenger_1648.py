"""Actual local unregistered public ferry boarding typology preview.
2026 photographed Jinling structural cues, older East Dongchang evidence.
No certified current lane assignment/gangway georegistration or verified
street connection. Generic illumination and water material only."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';D=J/'ferry-public-passenger-flow-prototype-1643';O=D/'actual-1648-local';O.mkdir(exist_ok=True);R=json.load(open(D/'report.json'));MD=json.load(open(D/'materials.json'));bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene

def world(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
def basic(n,c,rough,metal):
 m=bpy.data.materials.new(n);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
names=list(MD);mats=[]
for name,q in MD.items():
 m=basic('1648 '+name,q['baseColorCandidate'],q['roughness'],q['metallic']);N=m.node_tree.nodes;L=m.node_tree.links;b=N.get('Principled BSDF');em=q.get('emissionCandidate',0)
 if isinstance(em,(int,float))and em>0:b.inputs['Emission Color'].default_value=(*q['baseColorCandidate'],1);b.inputs['Emission Strength'].default_value=em
 if name in ('paving','light_paving','stone','plank','wood','rubber') or 'plank' in name:
  g=N.new('ShaderNodeNewGeometry');tex=N.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=75.;tex.inputs['Detail'].default_value=3.;L.new(g.outputs['Position'],tex.inputs['Vector']);mix=N.new('ShaderNodeMixRGB');L.new(tex.outputs['Fac'],mix.inputs[0]);col=np.array(q['baseColorCandidate']);mix.inputs[1].default_value=(*(col*.82),1);mix.inputs[2].default_value=(*(np.minimum(col*1.12,1)),1);L.new(mix.outputs[0],b.inputs['Base Color']);bu=N.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.22;bu.inputs['Distance'].default_value=.01;L.new(tex.outputs['Fac'],bu.inputs['Height']);L.new(bu.outputs[0],b.inputs['Normal'])
 mats.append(m)
def objload(path):
 V=[];F=[];M=[];mid=0
 for line in path.open():
  w=line.split()
  if not w:continue
  if w[0]=='v':V.append([float(x)for x in w[1:4]])
  elif w[0]=='usemtl':mid=names.index(w[1])
  elif w[0]=='f':
   a=[int(x.split('/')[0])-1 for x in w[1:]]
   for i in range(1,len(a)-1):F.append([a[0],a[i],a[i+1]]);M.append(mid)
 me=bpy.data.meshes.new('actual candidate '+path.stem);me.from_pydata([tuple(world(v))for v in V],[],F);me.update()
 for m in mats:me.materials.append(m)
 me.polygons.foreach_set('material_index',np.array(M,'i4'));ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob);return ob,len(F)
ob,n=objload(D/'jinling-+0.00.obj');water=basic('approximate local Huangpu water',(.055,.081,.076),.19,.12);N=water.node_tree.nodes;L=water.node_tree.links;b=N.get('Principled BSDF');g=N.new('ShaderNodeNewGeometry');noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=1.4;noise.inputs['Detail'].default_value=3.;L.new(g.outputs['Position'],noise.inputs['Vector']);bu=N.new('ShaderNodeBump');bu.inputs['Distance'].default_value=.055;bu.inputs['Strength'].default_value=.32;L.new(noise.outputs['Fac'],bu.inputs['Height']);L.new(bu.outputs[0],b.inputs['Normal']);me=bpy.data.meshes.new('local proxy water');me.from_pydata([tuple(world(v))for v in [[-1,-2,-90],[100,-2,-90],[100,-2,90],[-1,-2,90]]],[],[[3,2,1,0]]);me.update();me.materials.append(water);o=bpy.data.objects.new(me.name,me);s.collection.objects.link(o)
DA=J/'external-day-assets-1629';A=json.load(open(DA/'official-assets-public.json'));asset=next(x for x in A['assets']if x['asset']=='mud_road_puresky'and x['map']=='hdri');s.world=bpy.data.worlds.new('generic real overcast sky');s.world.use_nodes=True;N=s.world.node_tree.nodes;L=s.world.node_tree.links;t=N.new('ShaderNodeTexEnvironment');t.image=bpy.data.images.load(str(DA/asset['filename']));L.new(t.outputs[0],N.get('Background').inputs[0]);N.get('Background').inputs[1].default_value=.65
camd=bpy.data.cameras.new('local passenger eye');cam=bpy.data.objects.new(camd.name,camd);s.collection.objects.link(cam);s.camera=cam;camd.sensor_width=36;camd.lens=23.;camd.clip_end=500.;s.render.engine='CYCLES';s.cycles.samples=20;s.cycles.adaptive_threshold=.06;s.cycles.use_denoising=False;s.cycles.max_bounces=6;s.render.resolution_x=810;s.render.resolution_y=540;s.render.resolution_percentage=100
cases={'local-ticket-queue':([-1.2,1.65,-4.5],[8.,1.2,-2.5]),'local-gangway':([12.0,1.65,-2.5],[34.,.4,-2.5])};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases);rows=[];rep={'shapeTriangles':n,'source':'Oct14 2026 official/news photographed structural arrangement and Oct26 official ticket kiosk cues, local Jinling prototype; exact public lane/current align unknown','waterDatumM':-2.,'floorEyeDatumM':1.65,'geometryReport':R['verificationAggregate'],'limits':'Local unregistered module with generic sky/water and no surrounding city, no claimed continuous public route or boat position. All surfaces authored from dated factual sources, illumination inferred.'}
for key in keys:
 c,target=cases[key];cam.location=world(c);cam.rotation_euler=(world(target)-cam.location).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();hit,pt,n0,ix,oo,_=s.ray_cast(dg,cam.location,Vector((0,0,-1)),distance=2.1);s.render.filepath=str(O/(key+'.png'));t0=__import__('time').time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'cameraLocalM':c,'actualFloorHit':oo.name if hit else None,'floorHeightM':float(pt.z)if hit else None,'actualRender':True,'seconds':__import__('time').time()-t0});rep['renders']=rows;(O/'actual-local-public.json').write_text(json.dumps(rep,indent=2))
