"""Actual physical west candidate with measured Signal Tower and
short source-anchored ferry-side fixture geometry. No full rail
extrapolation or unconfirmed public entrance. Prior ground scene
unchanged; no old source textures overridden outside candidate."""
import bpy,bmesh,math,json,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_full_west_pavement_1582.py').read_text();exec(compile(src.split("# Keep guard, omit fabricated")[0],'west_ground_1582','exec'));J=p/'journey-expansion-1493';D=J/'gutzlaff-signal-physical-candidate';O=D/'actual-1588';O.mkdir(exist_ok=True);a=json.load(open(D/'gutzlaff-signal-public.json'));B=np.load(D/'gutzlaff-signal-mesh.npz')
hidden=[]
for ob in bpy.data.objects:
 if '440730276' in ob.name:ob.hide_render=True;hidden.append(ob.name)
mats=[]
for i,q in enumerate(a['materialNames']):
 m=m0('1588 Signal Tower '+q['name'],q['rgb'],q['roughness'],q.get('metallic',0));n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF')
 if i in (0,1,2,7,10,11):
  geo=n.new('ShaderNodeNewGeometry');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=28.;noise.inputs['Detail'].default_value=3;l.new(geo.outputs['Position'],noise.inputs['Vector']);mix=n.new('ShaderNodeMixRGB');l.new(noise.outputs['Fac'],mix.inputs[0]);c=np.array(q['rgb']);mix.inputs[1].default_value=(*(c*.74),1);mix.inputs[2].default_value=(*(np.minimum(c*1.1,1)),1);l.new(mix.outputs[0],b.inputs['Base Color']);bu=n.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.18;bu.inputs['Distance'].default_value=.022;l.new(noise.outputs['Fac'],bu.inputs['Height']);l.new(bu.outputs[0],b.inputs['Normal'])
 if 'emission'in q:b.inputs['Emission Color'].default_value=(1.,.55,.22,1);b.inputs['Emission Strength'].default_value=.65
 mats.append(m)
tower=mesh('1588 source-measured Signal Tower',B['vertices'],B['triangles'].tolist(),mats,B['material_ids'])
# Actual local near-ferry panel and lamp axes. No extrapolated rail;
# inferred stone pier support under measured lamp foot, square profile
# explicitly approximate, not measured pier exterior.
L=J/'near-ferry-measured-rail-lamps-1584';r=json.load(open(L/'report.json'));names=['shade','pole','rail','wire'];c=[(.80,.77,.62),(.10,.12,.11),(.045,.052,.054),(.14,.15,.15)];mats2=[m0('1588 fixture '+q,x,.32 if i==0 else .38,.04 if i==0 else .65)for i,(q,x)in enumerate(zip(names,c))];b=mats2[0].node_tree.nodes.get('Principled BSDF');b.inputs['Emission Color'].default_value=(1.,.86,.39,1.);b.inputs['Emission Strength'].default_value=2.4
def readOBJ(path):
 V=[];F=[];M=[];mat=0
 for line in path.read_text().splitlines():
  a0=line.split()
  if not a0:continue
  if a0[0]=='v':V.append([float(v)for v in a0[1:4]])
  if a0[0]=='usemtl':mat=names.index({'base_plate':'pole','cap':'pole'}.get(a0[1],a0[1]))
  if a0[0]=='f':F.append(tuple(int(v.split('/')[0])-1 for v in a0[1:]));M.append(mat)
 return mesh('1588 '+path.stem,np.array(V),F,mats2,M)
for path0 in L.glob('*.obj'):readOBJ(path0)
p0=[(242.229,-1.257,570.781),(249.028,-1.193,579.052)];stone=m0('1588 explicitly inferred lamp support pier',(.38,.40,.39),.82);lights=[]
for i,q in enumerate(p0):
 q=np.array(q);gx=float(np.interp(295.+i*9,ST,YY));h0=max(.35,q[1]-gx);bpy.ops.mesh.primitive_cube_add(size=1,location=world([q[0],q[1]-h0/2,q[2]]));o0=bpy.context.object;o0.name='1588 inferred lamp pier %d'%i;o0.scale=(.63,.63,h0);o0.data.materials.append(stone)
 ll=bpy.data.lights.new('1588 approximate existing lamp glow %d'%i,'POINT');ll.energy=190;ll.color=(1.,.86,.49);ll.shadow_soft_size=.42;lo=bpy.data.objects.new(ll.name,ll);s.collection.objects.link(lo);lo.location=world([q[0],q[1]+3.03,q[2]]);lights.append(lo)
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True);set_route_sky_766(290,'dusk',True);bpy.app.driver_namespace['apply_selected_923']('dusk');s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.06;s.render.resolution_x=768;s.render.resolution_y=576;s.render.resolution_percentage=100;s.render.use_persistent_data=False;tex.inputs[0].default_value=1.;alph.inputs[0].default_value=1.
rows=[];keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['signal-from-walk-dusk','ferry-fixtures-dusk']
for key in keys:
 sta=200. if key.startswith('signal')else 295.;p0=pt(sta);C0=np.array([p0[0],float(np.interp(sta,ST,YY))+1.65,p0[1]])
 target=np.array([a['axisXZ'][0],10.,a['axisXZ'][1]])if key.startswith('signal')else np.array([246.,.3,574.])
 fw=target-C0;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=23.;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000;s.render.filepath=str(O/(key+'.png'));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);row={'case':key,'actualRender':True,'cameraWorldM':C0.tolist(),'seconds':time.time()-t,'hiddenLegacySignalObjects':hidden,'towerTriangles':len(B['triangles']),'measuredLampCount':2,'measuredRailIntervalM':1.408,'limits':'Candidate actual physical landmark and local fixtures anchored by selected training source rays; inferred pier profile and illumination, incomplete surrounding city and foliage, no full rail extrapolation or ferry access claim.'};rows.append(row);(O/'report-1588-public.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
