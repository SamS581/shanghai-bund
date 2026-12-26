"""Actual optional frozen public day reserve and normal translated on-route
walking-eye north views at daylight, dusk, night, and lateral offset.
No heldout image data used for scene or material fitting."""
import bpy,json,time,math,sys,os,numpy as np
from pathlib import Path
from mathutils import Matrix,Vector,Quaternion
from bpy_extras.object_utils import world_to_camera_view
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
D=Path.cwd()/'private-day-holdout';V=json.load(open(D/'manifest.json'))['views'];E=np.array(json.load(open(p/'physical-walk-envelope-500.json'))['samples']);variant=os.environ.get('BUND_ALT_VARIANT','base');out=p/'terminal-1175-actual'/variant;out.mkdir(parents=True,exist_ok=True);keys=sys.argv[sys.argv.index('--')+1:]
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=16;s.cycles.adaptive_threshold=.05;s.render.resolution_percentage=100
exec(compile((p/'actual_render_passes_417.py').read_text(),'actual_passes','exec'));outs=add_passes()
for key in keys:
 if key.startswith('held-'):
  i=int(key.split('-')[-1]);q=V[i];assert q['role']=='holdout' and q['provenance']=='public';mode='day';W=768;w,h=q['size'];H=round(h*W/w);K=np.asarray(q['K'],'f8');fx=K[0,0]*W/w;fy=K[1,1]*H/h;cx=K[0,2]*W/w;cy=K[1,2]*H/h;R=Quaternion(q['quatWXYZ']).to_matrix();C=Vector(q['cameraWorldM']);matched=True
 else:
  assert key in ('north-eye-day','north-eye-dusk','north-eye-night','north-offset-dusk','north-offset-night','north-west-dusk','central-north-night','magnolia-eye-night','south-offset-day','south-offset-night');mode=key.split('-')[-1];z=-175. if key.startswith(('north','magnolia')) else 55. if key.startswith('central') else 115.;lat=-1.1 if 'offset' in key else .6;x=float(np.interp(z,E[:,0],E[:,1]))+lat;C=Vector((x,gy(x,z)+1.65,z));assert E[0,0]<=z<=E[-1,0] and np.interp(z,E[:,0],E[:,2])<=lat<=np.interp(z,E[:,0],E[:,3]);target=[-72.,8.,z+10.] if key.startswith('north-west') else [710.,130.,-1289.] if key.startswith('magnolia') else [110.,9.,-620.];fw=np.array(target)-np.asarray(C);fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=Matrix(np.stack([rr,dd,fw]));W=768;H=512;fx=W/(2*math.tan(math.radians(70)/2));fy=fx;cx=W/2;cy=H/2;matched=False
 s.render.resolution_x=W;s.render.resolution_y=H;s.render.pixel_aspect_x=1.;s.render.pixel_aspect_y=fx/fy;mode_setup(mode);apply_optional_mode(mode,enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,mode=='day');sky=set_route_sky_766(float(C[2]),mode,True);bpy.app.driver_namespace['apply_selected_923'](mode)
 if mode=='night':
  primary=next(n for n in s.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT' and n.name!='766 secondary route sky');skyPath=p/('north-night-magnolia-1132/night-sky-north-1137.png' if variant in ('magnolia-haze','whole-windows','hyatt','terminal') else 'night-west-783/night-sky-west-786.png');primary.image=bpy.data.images.load(str(skyPath),check_existing=True);sky={'mode':'night','sourceWestHaze786':True,'northHaze1137':variant in ('magnolia-haze','whole-windows','hyatt')}
 cam=s.camera;cam.location=M@C;cam.rotation_euler=(M@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36*fx/W;cam.data.shift_x=(W/2-cx)/W;cam.data.shift_y=(cy-H/2)*(fx/fy)/W;cam.data.clip_end=5000;bpy.context.view_layer.update();err=[]
 for xx,yy in [(-.2,-.16),(.2,.16),(.1,-.1),(-.1,.12),(0.,0.)]:
  wp=M@(C+R.transposed()@Vector((xx*500,yy*500,500)));v=world_to_camera_view(s,cam,wp);err.append(math.hypot(v.x*W-(fx*xx+cx),(1-v.y)*H-(fy*yy+cy)))
 assert max(err)<.15,err
 file=out/(key+'.png');s.render.filepath=str(file);pass_path(outs,out/key);t=time.time();bpy.ops.render.render(write_still=True);assert file.stat().st_size>10000
 (out/(key+'-report.json')).write_text(json.dumps({'case':key,'variant':variant,'mode':mode,'matchedPublicReserve':matched,'cameraWorldM':list(C),'maxReprojectionErrorPx':max(err),'resolution':[W,H],'seconds':time.time()-t,'actual':True,'sky':sky,'limits':'Matched public holdout untouched by fit; translated eye view no reference claim. Same modeled 3D geometry in chosen mode.'},indent=2))
