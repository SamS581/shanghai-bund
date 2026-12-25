"""Physical night-light experiment: broad, world-anchored area sources approximate
reflected and direct spill from the real illuminated west-side buildings/street.
No camera-attached fill, no change to visible skyline, no measured lux claim.
Modeled candidate only; actual comparison with the previous night scene."""
import bpy,json,math,sys,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
p=Path.cwd()/'quality-pilot-387'
src=(p/'render_route_radiance_527.py').read_text()
exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'))
args=sys.argv[sys.argv.index('--')+1:];z=float(args[0]);head=args[1];lat=float(args[2]);power=float(args[3]);res=int(args[4])
mode_setup('night');apply_optional_mode('night',enable_near=True,enable_day_ground=True)
E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);x0=float(np.interp(z,E[:,0],E[:,1]));x=x0+lat
# Area sources are deliberately not luminaires or physical building surfaces.
# 16m-wide strip on the historic-building side, directed towards the promenade.
for zz in np.arange(E[0,0]-12,E[-1,0]+25,24):
 xx=float(np.interp(zz,E[:,0],E[:,1]));yy=gy(xx,zz)
 d=bpy.data.lights.new('573 inferred urban facade spill','AREA');d.shape='RECTANGLE';d.size=15;d.size_y=5;d.color=(1.,.78,.55);d.energy=power
 a=bpy.data.objects.new(d.name,d);s.collection.objects.link(a);a.location=Vector((xx-20,-zz,yy+8.));target=Vector((xx,-zz,yy+0.9));a.rotation_euler=(target-a.location).to_track_quat('-Z','Y').to_euler()
q=refs[head];R=Quaternion(q['quatWXYZ']).to_matrix();cam=s.camera;cam.location=M@Vector((x,gy(x,z)+1.65,z));cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.clip_end=5000
qa=p/'urban-spill-573-actual';qa.mkdir(exist_ok=True);s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.035;s.render.resolution_x=s.render.resolution_y=res;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outnodes=add_passes()
name=f'{z:g}-{head}-lat{lat:g}-power{power:g}';f=qa/(name+'.png');s.render.filepath=str(f);pass_path(outnodes,qa/name);start=time.time();bpy.ops.render.render(write_still=True);assert f.stat().st_size>10000
rep={'actual':True,'z':z,'heading':head,'lat':lat,'samples':24,'res':res,'modeledAreaStripEnergyW':power,'seconds':time.time()-start,'limits':'Approximate reflected spill from physical urban side; no measured lamp positions or absolute photometry. Must compare with actual night photographs and preserve distant scene.'};(qa/(name+'-report.json')).write_text(json.dumps(rep,indent=2));print(rep,flush=True)
