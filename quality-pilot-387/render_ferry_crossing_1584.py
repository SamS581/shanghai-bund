"""Actual daytime virtual passenger views along mapped Dongjin line.
Physical No.11 candidate with published dimensions, motion path mapped
not GPS; no verified boarding or actual night vessel claimed."""
import bpy,bmesh,numpy as np,json,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_ferry_berth_1563.py').read_text();exec(compile(src.split('# Actual shared-scene clearance')[0],'shared_ferry_1563','exec'));J=p/'journey-expansion-1493';D=J/'dongjin-crossing-motion-1583';O=D/'actual-1584';O.mkdir(exist_ok=True);route=json.load(open(D/'dongjin-motion-1583-public.json'));samples=route['pathSamples'];A=np.load(J/'ferry11-physical-1528/ferry11-1528-mesh.npz');local=A['V'];FF=[tuple(v[v>=0])for v in A['F']]
for o in vessels.values():o.hide_render=True
# physically based approximate broad Huangpu colors, waves in scene
# geometry not an image plate; longitudinal/wind-scale noise ripple.
for mat0 in [terrain[1]]:
 n=mat0.node_tree.nodes;l=mat0.node_tree.links;b=n.get('Principled BSDF');b.inputs['Base Color'].default_value=(.12,.18,.16,1);b.inputs['Roughness'].default_value=.25;g=n.new('ShaderNodeNewGeometry');t=n.new('ShaderNodeTexNoise');t.inputs['Scale'].default_value=1.8;t.inputs['Detail'].default_value=4;l.new(g.outputs['Position'],t.inputs['Vector']);t2=n.new('ShaderNodeTexNoise');t2.inputs['Scale'].default_value=9.;t2.inputs['Detail'].default_value=2;l.new(g.outputs['Position'],t2.inputs['Vector']);bu=n.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.24;bu.inputs['Distance'].default_value=.085;l.new(t.outputs['Fac'],bu.inputs['Height']);bu2=n.new('ShaderNodeBump');bu2.inputs['Strength'].default_value=.12;bu2.inputs['Distance'].default_value=.025;l.new(t2.outputs['Fac'],bu2.inputs['Height']);l.new(bu.outputs[0],bu2.inputs['Normal']);l.new(bu2.outputs[0],b.inputs['Normal'])
# Soft daylight from real overcast reference colors, approximate.
sun=bpy.data.lights.new('1584 overcast daylight','SUN');sun.energy=1.0;sun.angle=math.radians(11);so=bpy.data.objects.new(sun.name,sun);s.collection.objects.link(so);so.rotation_euler=(.5,-.4,.2);w=s.world.node_tree.nodes.get('Background');w.inputs[0].default_value=(.67,.76,.89,1);w.inputs[1].default_value=.85
# Moving ferry exact passenger local transform follows smooth map path.
boat=None;rows=[];s.cycles.samples=8;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.065;s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_persistent_data=False
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['25pct-outer-deck-day','50pct-bund-facing-day','75pct-pudong-facing-day']
def local_to_world(xyz,o,x,z):
 p0=np.asarray(xyz);xz=o[[0,2]]+p0[...,0,None]*x+p0[...,2,None]*z;return np.stack([xz[...,0],p0[...,1]+o[1],xz[...,1]],-1)
for key in keys:
 frac=float(key.split('pct')[0])/100;idx=min(range(len(samples)),key=lambda i:abs(samples[i]['distanceM']-frac*route['smoothedCandidateLengthM']));r=samples[idx];o=np.array([r['originXZ'][0],datum,r['originXZ'][1]]);x=np.array(r['localXDirectionXZ']);z=np.array(r['localZDirectionXZ']);VV=local_to_world(local,o,x,z)
 if boat is not None:bpy.data.objects.remove(boat,do_unlink=True)
 boat=mesh0('1584 moving physical Ferry11',VV,FF,A['M'],fmats)
 # Actual normal standing eye at modeled public deck perimeter. View
 # across the city, not an externally pasted panoramic image.
 C0=local_to_world([0.,3.34+1.65,4.15],o,x,z)
 target=np.array([20.,10.,0.])if 'bund-facing'in key else np.array([870.,55.,-245.])if 'pudong'in key else local_to_world([-30.,4.,8.],o,x,z)
 fw=target-C0;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=23.;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000;s.render.filepath=str(O/(key+'.png'));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);row={'case':key,'actualRender':True,'candidateAnimationTimeS':r['t'],'mappedCandidateDistanceM':r['distanceM'],'cameraWorldM':C0.tolist(),'seconds':time.time()-t,'limits':'Actual virtual candidate using independently modeled ferry and mapped service line; precise route, operating vessel/time, docking and real cabin access not established. Broad city geometry not lifelike yet.'};rows.append(row);(O/'report-1584-public.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
