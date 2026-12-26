"""Candidate actual walking-height render of the measured Bund extension.
Observed dusk pavement on fitted common plane; explicit holes use physical
stone. Vegetation anchored to multi-camera voxels, rail/planter visual
geometry approximate (rail fit refused exact promotion). No playable
route or collision claims; original composed scene not overwritten."""
import bpy,math,json,numpy as np,time,sys,os
from pathlib import Path
from mathutils import Vector,Matrix
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';D=J/'west-join-blended-1553';D.mkdir(exist_ok=True)
src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'old_route_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'restore_composed_hook_959.py').read_text(),'selected923','exec'))
a=json.load(open(J/'west-join-ground-atlas-1541/join-ground-atlas-1541-public.json'));atlas_area=a['supportedAreaM2'];base=np.array(a['planeOriginXZ']);abc=np.array(a['planeABC']);v=np.load(J/'west-join-static-fusion-1544/join-fused-voxels-1544-private.npz');path=v['path'];cum=v['station'];rail=json.load(open(J/'west-join-rail-fit-1548/join-rail-1548-public.json'));V=[];F=[];MAT=[]
def world(q):return Vector((q[0],-q[2],q[1]))
def gy0(x,z):return abc[0]*(x-base[0])+abc[1]*(z-base[1])+abc[2]
def m0(name,col,rough=.75,metal=0):
 m=bpy.data.materials.new('1549 '+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
def mathnode(n,l,op,a,b=None):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,x in enumerate([a,b]):
  if x is None:continue
  if isinstance(x,(int,float,np.number)):q.inputs[i].default_value=float(x)
  else:l.new(x,q.inputs[i])
 return q.outputs[0]
ground=m0('physical stone and observed dusk plane',(.28,.29,.28),.83);nt=ground.node_tree;n=nt.nodes;l=nt.links;bs=n.get('Principled BSDF');gg=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(gg.outputs['Position'],sep.inputs[0]);uv=n.new('ShaderNodeCombineXYZ');ox,oz=a['originXZ'];W,H=a['atlasSize'];pitch=a['pitchM'];l.new(mathnode(n,l,'DIVIDE',mathnode(n,l,'SUBTRACT',sep.outputs['X'],ox),W*pitch),uv.inputs[0]);l.new(mathnode(n,l,'ADD',1.,mathnode(n,l,'DIVIDE',mathnode(n,l,'ADD',sep.outputs['Y'],oz),H*pitch)),uv.inputs[1]);im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(J/'west-join-ground-blend-1552/join-ground-dusk-blend-candidate.png'));im.extension='CLIP';l.new(uv.outputs[0],im.inputs['Vector']);em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs['Color']);em.inputs['Strength'].default_value=1.;mix=n.new('ShaderNodeMixShader');l.new(im.outputs['Alpha'],mix.inputs[0]);l.new(bs.outputs[0],mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],n.get('Material Output').inputs['Surface'])
# PBR seam/stone only for unobserved area; exact source alpha preserved.
noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=21.;noise.inputs['Detail'].default_value=2.5;l.new(gg.outputs['Position'],noise.inputs['Vector']);bu=n.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.15;bu.inputs['Distance'].default_value=.025;l.new(noise.outputs['Fac'],bu.inputs['Height']);l.new(bu.outputs[0],bs.inputs['Normal'])
# Apply subtle procedural stone grain only on inferred/unobserved texels.
prov=n.new('ShaderNodeTexImage');prov.image=bpy.data.images.load(str(J/'west-join-ground-blend-1552/join-ground-provenance-1552.png'));prov.image.colorspace_settings.name='Non-Color';prov.extension='CLIP';l.new(uv.outputs[0],prov.inputs['Vector']);pr=n.new('ShaderNodeSeparateColor');l.new(prov.outputs['Color'],pr.inputs['Color']);observed=mathnode(n,l,'GREATER_THAN',pr.outputs[0],.9);missing=mathnode(n,l,'SUBTRACT',1.,observed)
grain=mathnode(n,l,'ADD',.91,mathnode(n,l,'MULTIPLY',noise.outputs['Fac'],.14));xx=mathnode(n,l,'FRACT',mathnode(n,l,'DIVIDE',sep.outputs['X'],1.15));yy=mathnode(n,l,'FRACT',mathnode(n,l,'DIVIDE',sep.outputs['Y'],.57));joint=mathnode(n,l,'MAXIMUM',mathnode(n,l,'LESS_THAN',xx,.012),mathnode(n,l,'LESS_THAN',yy,.018));grain=mathnode(n,l,'MULTIPLY',grain,mathnode(n,l,'SUBTRACT',1.,mathnode(n,l,'MULTIPLY',joint,.13)));tint=mathnode(n,l,'ADD',observed,mathnode(n,l,'MULTIPLY',missing,grain));mul=n.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1.;l.new(im.outputs['Color'],mul.inputs[1]);l.new(tint,mul.inputs[2]);l.new(mul.outputs[0],em.inputs['Color']);l.new(mathnode(n,l,'ADD',.92,mathnode(n,l,'MULTIPLY',observed,.08)),mix.inputs[0])

stone=m0('raised gray planter stone',(.29,.31,.29),.82);railmat=m0('dark painted steel',(.045,.055,.047),.39,.60);trim=m0('timber bench cap',(.15,.08,.04),.67);trunk=m0('bark material',(.11,.085,.055),.92)
def mesh(name,v,f,materials,mi=None):
 me=bpy.data.meshes.new(name);me.from_pydata([tuple(world(q))for q in v],[],f);me.update();o=bpy.data.objects.new(name,me);s.collection.objects.link(o)
 for m in materials:me.materials.append(m)
 if mi is not None:me.polygons.foreach_set('material_index',np.asarray(mi,'i4'))
 return o
def center(s0):
 z=np.interp(s0,cum,path[:,1]);x=np.interp(s0,cum,path[:,0]);a0=min(np.searchsorted(cum,s0,side='right')-1,len(path)-2);a0=max(0,a0);d=path[a0+1]-path[a0];d/=np.linalg.norm(d);return np.array([x,z]),np.array([d[1],-d[0]])
# Physical projected ground extends only the observed 60m camera corridor.
st=np.linspace(25,cum[-1],max(2,int((cum[-1]-25)*4)+1));v0=[]
for s0 in st:
 c,e=center(s0);east=np.interp(s0,rail['stationKnotsM'],rail['lateralKnotsM']);west=-10.8
 for k in np.linspace(west,east,25):
  X,Z=c+e*k;v0.append([X,gy0(X,Z)+.035,Z])
f=[]
for k in range(len(st)-1):
 for j0 in range(24):i=k*25+j0;f.append((i,i+1,i+26,i+25))
go=mesh('1549 candidate ground surface',v0,f,[ground])
# Approximate actual fencing and planted raised wall, use candidate
# offsets only to render and explicitly reject exact nav promotion.
vv=[];ff=[];mm=[]
def box(C,u,v,w,mi):
 C=np.asarray(C);u=np.asarray(u);v=np.asarray(v);w=np.asarray(w);k=len(vv);vv.extend([(C+a*u+b*v+c*w).tolist()for a,b,c in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,-1),(1,-1,1),(1,1,1),(-1,1,1)]])
 # Correct top back vertex.
 vv[k+4]=(C-u-v+w).tolist();ff.extend([tuple(k+i for i in xx)for xx in [(3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]]);mm.extend([mi]*6)
def segbox(a,b,width,height,mi):
 a=np.array(a);b=np.array(b);delta=b-a;u=delta*.5;w=np.array([0.,height/2,0.]);vv0=np.array([-delta[2],0.,delta[0]]);vv0=vv0/max(np.linalg.norm(vv0),1e-6)*width/2;box((a+b)/2,u,vv0,w,mi)
# Static source shows thin black metal rails above a pale stone base,
# periodic stone piers. Candidate paint/geometry approximate.
samp=np.linspace(27,cum[-1],int((cum[-1]-27)/1.8)+1);eastPts=[];westPts=[]
for s0 in samp:
 c,e=center(s0);offset=np.interp(s0,rail['stationKnotsM'],rail['lateralKnotsM']);q=c+e*offset;eastPts.append([q[0],gy0(*q),q[1]]);q=c-e*11.;westPts.append([q[0],gy0(*q),q[1]])
for i in range(len(samp)-1):
 a=np.array(eastPts[i]);b=np.array(eastPts[i+1]);segbox(a+[0,.16,0],b+[0,.16,0],.32,.30,0)
 for hh in [.44,.70,1.06]:segbox(a+[0,hh,0],b+[0,hh,0],.035,.038,1)
 for t in [.18,.36,.54,.72,.90]:
  q=a+(b-a)*t;box(q+[0,.68,0],[.027,0,0],[0,0,.027],[0,.37,0],1)
 if i%3==0:box(a+[0,.47,0],[.21,0,0],[0,0,.21],[0,.46,0],0)
 a=np.array(westPts[i]);b=np.array(westPts[i+1]);segbox(a+[0,.29,0],b+[0,.29,0],.48,.55,0);segbox(a+[0,.60,0],b+[0,.60,0],.55,.10,2)
edge=mesh('1549 visual candidate railing and planting seat',vv,ff,[stone,railmat,trim],mm)
# Multi-camera vegetation cells physically populate new near-field canopy.
P0=v['xyz'];lab=v['label'];rgb=v['rgb'];hh=v['heightAbovePlane'];ok=(lab==8)&(P0[:,2]>294)&(hh>2.)&(hh<15.);P0=P0[ok];rgb=rgb[ok]
palette=[(.035,.075,.024),(.062,.095,.026),(.085,.13,.036),(.11,.15,.040),(.048,.10,.035)]
leafmat=[m0('leaf %d'%i,c,.72)for i,c in enumerate(palette)]
rg=np.random.default_rng(1549);verts=[];faces=[];mi=[]
for i,q in enumerate(P0):
 for k in range(18):
  C0=q+rg.uniform(-.30,.30,3);u=rg.normal(size=3);u/=np.linalg.norm(u);w=np.cross(u,[0,1,0]);w/=max(np.linalg.norm(w),1e-7);w+=np.array([0,rg.uniform(-.3,.3),0]);w/=np.linalg.norm(w);l0=rg.uniform(.08,.18);b0=l0*.34;idx=len(verts);verts.extend([(C0-u*l0).tolist(),(C0+w*b0).tolist(),(C0+u*l0).tolist(),(C0-w*b0).tolist()]);faces.append((idx,idx+1,idx+2,idx+3));mi.append(int(rg.integers(len(palette))))
canopy=mesh('1549 measured-voxel anchored physical foliage',verts,faces,leafmat,mi)
# Inferred trunks under high point density every ~9m; source canopy
# occupancy supports location but individual trunks not measured.
vv=[];ff=[];mm=[]
for z0 in np.arange(300,351,8.):
 sel=abs(P0[:,2]-z0)<4
 if sel.sum()<30:continue
 x0=float(np.median(P0[sel,0]));g0=gy0(x0,z0);height=float(np.median(P0[sel,1])-g0);box([x0,g0+height*.45,z0],[.19,0,0],[0,0,.19],[0,height*.45,0],0)
mesh('1549 inferred tree trunks',vv,ff,[trunk],mm)
print('1549 geometry',len(st),len(P0),len(faces),flush=True)
# Actual dusk shared world. Existing scene keeps its established setup.
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True);set_route_sky_766(290,'dusk',True);bpy.app.driver_namespace['apply_selected_923']('dusk')
s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=14;s.cycles.adaptive_threshold=.055;s.render.resolution_x=768;s.render.resolution_y=576;s.render.resolution_percentage=100
rows=[]
for key,s0 in [('join-walk-dusk',44.),('extended-walk-dusk',80.)]:
 c,e=center(s0);q0=np.array([c[0],gy0(*c)+1.65,c[1]]);target,e0=center(min(s0+13,cum[-1]));fw=np.array([target[0]-q0[0],-.06,target[1]-q0[2]]);fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(q0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(78)/2));cam.data.shift_x=cam.data.shift_y=0;cam.data.clip_end=5000;s.render.filepath=str(D/(key+'.png'));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);row={'case':key,'actual':True,'stationM':s0,'cameraWorldM':q0.tolist(),'seconds':time.time()-t,'candidateGroundAtlasAreaM2':atlas_area,'inferredColorFallback':True,'vegetationAnchorVoxels':int(len(P0)),'limits':'Normal eye-height candidate in shared coordinate scene; near rail/planter exact position rejected, visual candidate only. Source appearance dusk surface, unobserved cells physically shaded. No safe navigation or final route claim.'};rows.append(row);(D/'report-1549-public.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
