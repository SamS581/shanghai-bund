"""Add historically photographed intermediate lamp plinth, preserving continuous wall/deck."""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';D=J/'signal-middle-plinth-1801';A=J/'signal-south-parapet-views-1769';O=J/'signal-middle-plinth-render-1803';O.mkdir(exist_ok=True);f=json.load(open(D/'middle-plinth-fit-public.json'));q=f['features'];R=np.array(q['rightFrontCap']['worldXYZ']);L=np.array(q['leftFrontCap']['worldXYZ']);B=np.array(q['rightFrontBase']['worldXYZ']);M=np.array(q['mastBase']['worldXYZ']);e=L[[0,2]]-R[[0,2]];e/=np.linalg.norm(e);n=np.array([e[1],-e[0]]);n=n if n[0]>0 else -n
s=bpy.context.scene;c=s.camera;rep={'limits':'Measured intermediate mast foot and approximate 2.48m stone plinth fit. Front shifted 0.38m landward to close the interface with the independently fitted wall; height and cap approximate. No nav change. Actual independent 79/80 and physical eye-height rendered.','sampledFixtureWidthM':f['widthM'],'heightM':f['heightM'],'mastReserveResidualPx':q['mastBase']['reserveResidualPx'],'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def v(xz,y):return [float(xz[0]),float(y),float(xz[1])]
def boxmesh(name,a,b,lo,hi,depth,mi):
 vv=[v(a,lo),v(b,lo),v(b-n*depth,lo),v(a-n*depth,lo),v(a,hi),v(b,hi),v(b-n*depth,hi),v(a-n*depth,hi)];ff=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)];me=bpy.data.meshes.new(name);me.from_pydata([tuple(w(p))for p in vv],[],ff);me.update();ob=bpy.data.objects.new(name,me);s.collection.objects.link(ob);me.materials.append(mi)
cap=bpy.data.materials['1792 pale stone coping'];stone=bpy.data.materials['1792 physical weathered granite wall'];gray=bpy.data.materials['1792 rectangular matte lamp mast'];lamp=bpy.data.materials['1792 warm pale lamp diffuser']
aa=R[[0,2]]+n*.38;bb=L[[0,2]]+n*.38;h=float((R[1]+L[1])/2);boxmesh('1803 intermediate photographed plinth body',aa,bb,B[1],h-.09,1.02,stone);boxmesh('1803 intermediate photographed plinth cap',aa+n*.04,bb+n*.04,h-.10,h,1.10,cap)
# Same observed rectangular family as the first plinth, approximate upper mast height.
head=M[1]+2.70;top=M[1]+3.40
for yy,height,scale,mat in [(M[1],head-M[1]-.16,.15,gray),(head-.16,.35,.18,lamp),(head+.19,top-head-.19,.15,gray)]:
 bpy.ops.mesh.primitive_cube_add(size=1,location=w([M[0],yy+height/2,M[2]]));o=bpy.context.object;o.name='1803 intermediate measured visual mast';o.dimensions=(scale,scale,height);bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);o.data.materials.append(mat)
cams={x['row']:x for x in json.load(open(A/'parapet-camera-public.json'))['views']};crop=[0,490,1100,830];s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=22;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def render(lab):
 s.render.filepath=str(O/(lab+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-t});(O/'middle-plinth-render-public.json').write_text(json.dumps(rep,indent=2))
for i in [79,80]:
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H;render(str(i)+'-candidate')
# A true eye-height ray intersection, not a four-metre source-camera view.
deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];xz=[242.58,581.85];inv=deck.matrix_world.inverted();ok,p,n0,ix=deck.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok
height=float((deck.matrix_world@p).z);pos=np.array([xz[0],height+1.65,xz[1]]);tar=pos+np.array([-25.,1.,8.]);c.location=w(pos);c.rotation_euler=(w(tar)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=1050;s.render.resolution_y=660;c.data.lens=36*620/1050;s.cycles.samples=36;s.cycles.adaptive_threshold=.1;rep['eyeHeightM']=1.65;rep['cameraXYZ']=pos.tolist();rep['groundY']=height;render('actual-eyeheight-west');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-middle-plinth-1803.blend'))
