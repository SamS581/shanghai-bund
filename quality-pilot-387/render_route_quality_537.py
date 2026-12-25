"""Render an arbitrary actual walking-envelope station from the physical
quality pilot. Offline Cycles, not an interactive runtime. Usage:
blender -b quality-pilot-387/quality-pilot-535-diverse-selected.blend -t 8 \
 -P quality-pilot-387/render_route_quality_537.py -- 92.93 east dusk 0 896 32 route-four-water
The source data remain private. Day/night use the existing fixed physical
geometry and mode-specific source transfer only; new local photo radiance is
dusk-only. Choose base to disable the local distant appearance trial.
"""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_route_radiance_527.py').read_text()
exec(compile(src.split("\nargs=sys.argv")[0],'route_quality_shared','exec'))
args=sys.argv[sys.argv.index('--')+1:]
assert len(args)==7,'required: z heading mode lateral resolution samples variant'
z=float(args[0]);head=args[1];mode=args[2];lateral=float(args[3]);resolution=int(args[4]);samples=int(args[5]);variant=args[6]
assert mode in ('day','dusk','night') and head in refs
assert variant in ('base','route-four','route-four-water','route-virtual-water','route-smooth-virtual-water','route-smooth-virtual-consensus-water')
envelope=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples'])
assert envelope[0,0]<=z<=envelope[-1,0], 'station outside validated physical envelope'
x0=float(np.interp(z,envelope[:,0],envelope[:,1]));lo=float(np.interp(z,envelope[:,0],envelope[:,2]));hi=float(np.interp(z,envelope[:,0],envelope[:,3]));assert lo<=lateral<=hi,'lateral outside conservative envelope'
x=x0+lateral;C=Vector((x,gy(x,z)+1.65,z));q=refs[head];R=Quaternion(q['quatWXYZ']).to_matrix()
mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True)
cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000.
if mode=='dusk' and variant!='base':
 try:ids,weights=select(C.z,smooth='smooth' in variant)
 except AssertionError:
  # Near the two sampled endpoints, only one-sided training neighbors are
  # available. Do not extrapolate beyond the documented physical envelope.
  nearest=sorted(sources.values(),key=lambda q:abs(q['C'][2]-C.z))[:4];assert len(nearest)==4 and max(abs(q['C'][2]-C.z) for q in nearest)<20
  ids=[q['sourceId'] for q in nearest];ds=np.array([abs(q['C'][2]-C.z) for q in nearest]);w=1/(ds+1.5)**1.75;weights=(w/w.sum()).tolist()
 o=new_proxy(ids,weights,virtualC=C if 'virtual' in variant else None);restore=cut_solid(ids)
 if variant.endswith('-water'):restore.append(water_sources(ids,weights,consensus='consensus' in variant))
else:variant='base'
qa=p/'route-quality-537';qa.mkdir(exist_ok=True);s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=samples;s.cycles.adaptive_threshold=.035;s.render.resolution_x=s.render.resolution_y=resolution;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes()
name=f'{z:g}-{head}-{mode}-lat{lateral:g}-{resolution}-{variant}';f=qa/(name+'.png');s.render.filepath=str(f);pass_path(outnodes,qa/name);t=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>10000
rep={'actualRender':True,'stationZ':z,'heading':head,'lightingMode':mode,'lateralOffsetM':lateral,'eyeHeightM':1.65,'resolution':[resolution,resolution],'samples':samples,'variant':variant,'seconds':time.time()-t,'limits':'Offline physical scene quality pilot; preliminary walk envelope, not realtime/collision certified. Dusk local appearance only.'};(qa/(name+'-report.json')).write_text(json.dumps(rep,indent=2));print(rep,flush=True)
