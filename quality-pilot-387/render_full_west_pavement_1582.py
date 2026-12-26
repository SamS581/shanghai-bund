"""Actual candidate extended west promenade at normal walking height.
Shared composed scene and previous 89m join retained with continuous
height seam, new 337m curvilinear photo-ground chart; exact observed
stair guard and open notch, unconfirmed descent omitted. No arbitrary
railing extrapolation or navigability/complete scenery claim."""
import bpy,bmesh,math,json,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_join_blended_1553.py').read_text();exec(compile(src.split('# Actual dusk shared world')[0],'prior_join_1553','exec'));J=p/'journey-expansion-1493';D=J/'west-full-ground-hires-1573';O=D/'actual-1582';O.mkdir(exist_ok=True)
g=np.load(J/'west-full-ground-direct-1570/direct-ground-profile-private.npz');PTH=g['cameraPath'];SS=g['cameraStation'];ST=g['station'];YY=g['smoothedY'];A=np.load(D/'full-west-ground-mesh-private.npz');V0=A['V'];F0=A['F'];UV=A['uv'];stmesh=A['stations'];lateral=A['lateral']
def pt(q):
 return np.array([np.interp(q,SS,PTH[:,0]),np.interp(q,SS,PTH[:,1])])
seamStation=4.0;seam=pt(seamStation);tangent=pt(seamStation+1)-pt(seamStation-1);tangent/=np.linalg.norm(tangent)
# Cut old candidate at a shared station plane, not destructive in
# source file. Ground meshes otherwise overlap. New starts at nearest
# mesh row to exact seam, with a short height blend to old plane.
bm=bmesh.new();bm.from_mesh(go.data);drop=[]
for f0 in bm.faces:
 mid=f0.calc_center_median();q=np.array([mid.x,-mid.y])
 if np.dot(q-seam,tangent)>.03:drop.append(f0)
if drop:bmesh.ops.delete(bm,geom=drop,context='FACES')
bm.to_mesh(go.data);bm.free();go.data.update();print('1582 previous seam faces truncated',len(drop),flush=True)
# Candidate opening actual guard dimensions from source measured anchors.
SD=J/'signal-tower-landward-stair-prototype-1571';sa=json.load(open(SD/'report.json'));origin=np.array(sa['frameOriginXYZ'])[[0,2]];longitud=np.array(sa['longitudinalDirectionXZ']);landward=np.array(sa['landwardDirectionXZ']);local=np.array(sa['openingLocalS_T']);poly=origin+local[:,0,None]*longitud+local[:,1,None]*landward
if np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1))<0:poly=poly[::-1]
def cross(a,b):return float(a[0]*b[1]-a[1]*b[0])
def clip_side(v,a,b,inside):
 if len(v)<3:return []
 d=b-a;out=[]
 for i,x in enumerate(v):
  y=v[(i+1)%len(v)];dx=cross(d,x[[0,2]]-a);dy=cross(d,y[[0,2]]-a);ix=dx>=-1e-8 if inside else dx<=1e-8;iy=dy>=-1e-8 if inside else dy<=1e-8
  if ix:out.append(x)
  if ix!=iy:out.append(x+(y-x)*(dx/(dx-dy)))
 return out
def subtract(v,bound):
 rem=list(v);out=[]
 for a,b in zip(bound,np.roll(bound,-1,axis=0)):
  if len(rem)<3:break
  ext=clip_side(rem,a,b,False);rem=clip_side(rem,a,b,True)
  if len(ext)>=3:out.append(ext)
 return out,rem
# Seam blend only within 5m new ground; preserve 1570 observed heights
# onward. UV stays exact across cut interpolation.
vv=V0.copy();s0=np.repeat(stmesh,len(lateral));w=np.clip((s0-seamStation)/5.,0,1);oldY=np.array([gy0(x,z)for x,z in vv[:,[0,2]]]);vv[:,1]=vv[:,1]*w+oldY*(1-w)+.035;vuv=np.c_[vv,UV];vertices=[];uvs=[];faces=[];cutCount=0;cutArea=0.;keep0=np.min(s0[F0],axis=1)>=seamStation-.25
def addtri(tr):
 idx=len(vertices);vertices.extend([tuple(world(v[:3]))for v in tr]);uvs.extend([tuple(v[3:5])for v in tr]);faces.append((idx,idx+1,idx+2))
for f0 in F0[keep0]:
 tr=vuv[f0];XZ=tr[:,[0,2]]
 if (XZ.max(0)<poly.min(0)).any()or(XZ.min(0)>poly.max(0)).any():addtri(tr);continue
 out,inside=subtract(tr,poly)
 if len(inside)>=3:
  q0=np.array(inside)[:,[0,2]];ar=abs(sum(cross(q0[i],q0[(i+1)%len(q0)])for i in range(len(q0))))/2
  if ar>1e-7:cutCount+=1;cutArea+=ar
  else:addtri(tr);continue
 for ps in out:
  for k in range(1,len(ps)-1):
   ar=abs(cross(ps[k][[0,2]]-ps[0][[0,2]],ps[k+1][[0,2]]-ps[0][[0,2]]))
   if ar>1e-7:addtri([ps[0],ps[k],ps[k+1]])
# Physical stone and source-guided color, use same UV for 5cm and 2.5cm.
mat0=m0('1582 continuous actual pavement candidate',(.28,.29,.29),.82);n=mat0.node_tree.nodes;l=mat0.node_tree.links;b=n.get('Principled BSDF');uv=n.new('ShaderNodeTexCoord');S=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],S.inputs[0]);hi=n.new('ShaderNodeTexImage');hi.image=bpy.data.images.load(str(D/'full-west-dusk-candidate-fill-private.png'));hi.extension='CLIP';l.new(uv.outputs['UV'],hi.inputs['Vector']);co=n.new('ShaderNodeTexImage');co.image=bpy.data.images.load(str(J/'west-full-ground-atlas-1571/full-west-dusk-candidate-fill-private.png'));co.extension='CLIP';l.new(uv.outputs['UV'],co.inputs['Vector'])
tex=n.new('ShaderNodeMixRGB');l.new(co.outputs['Color'],tex.inputs[1]);l.new(hi.outputs['Color'],tex.inputs[2]);tex.inputs[0].default_value=1.;alph=n.new('ShaderNodeMixRGB');l.new(co.outputs['Alpha'],alph.inputs[1]);l.new(hi.outputs['Alpha'],alph.inputs[2]);alph.inputs[0].default_value=1.
# Estimated physically fine real-scale joints and granite micrograin,
# source texture remains primary. World chart 16m x337.65m.
u=mathnode(n,l,'MULTIPLY',S.outputs['X'],16.);v=mathnode(n,l,'MULTIPLY',S.outputs['Y'],337.65)
x=mathnode(n,l,'FRACT',mathnode(n,l,'DIVIDE',u,.60));y=mathnode(n,l,'FRACT',mathnode(n,l,'DIVIDE',v,1.15));joint=mathnode(n,l,'MAXIMUM',mathnode(n,l,'LESS_THAN',x,.018),mathnode(n,l,'LESS_THAN',y,.013));geo=n.new('ShaderNodeNewGeometry');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=45.;noise.inputs['Detail'].default_value=3.;l.new(geo.outputs['Position'],noise.inputs['Vector']);grain=mathnode(n,l,'ADD',.93,mathnode(n,l,'MULTIPLY',noise.outputs['Fac'],.13));shade=mathnode(n,l,'MULTIPLY',grain,mathnode(n,l,'SUBTRACT',1.,mathnode(n,l,'MULTIPLY',joint,.15)));rgb=n.new('ShaderNodeMixRGB');rgb.blend_type='MULTIPLY';rgb.inputs[0].default_value=.78;l.new(tex.outputs[0],rgb.inputs[1]);l.new(shade,rgb.inputs[2]);bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=.014;bump.inputs['Strength'].default_value=.2;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal']);l.new(rgb.outputs[0],b.inputs['Base Color'])
em=n.new('ShaderNodeEmission');l.new(rgb.outputs[0],em.inputs['Color']);em.inputs[1].default_value=.95;mix=n.new('ShaderNodeMixShader');l.new(b.outputs[0],mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(alph.outputs[0],mix.inputs[0]);l.new(mix.outputs[0],n.get('Material Output').inputs['Surface'])
me=bpy.data.meshes.new('1582 extended curvilinear floor with source notch');me.from_pydata(vertices,[],faces);me.update();me.materials.append(mat0);uv0=me.uv_layers.new(name='actual metric atlas');uv0.data.foreach_set('uv',np.array(uvs,'f4').ravel());floor=bpy.data.objects.new('1582 extended photographic pavement',me);s.collection.objects.link(floor)
# Actual source-constrained guard only, not unverified stair flight.
names=['stone','darkMetal','cable','grout','paving','inferredStone','inferredLower'];palette=[(.59,.58,.55),(.042,.048,.05),(.19,.2,.21),(.25,.24,.24),(.53,.52,.5),(.56,.55,.52),(.43,.43,.41)];mats=[m0('1582 stair '+x,c,.62,.4 if i in (1,2)else 0.)for i,(x,c)in enumerate(zip(names,palette))]
def importObj(path):
 V=[];F=[];M=[];m=0
 for s0 in path.read_text().splitlines():
  a=s0.split()
  if not a:continue
  if a[0]=='v':V.append([float(x)for x in a[1:4]])
  if a[0]=='usemtl':m=names.index(a[1])
  if a[0]=='f':F.append([int(i.split('/')[0])-1 for i in a[1:]]);M.append(m)
 return mesh('1582 '+path.stem,np.array(V),F,mats,M)
guard=importObj(SD/'source-constrained-guard.obj')
# Keep guard, omit fabricated lower floor and descent. Actual notch is
# visible in ground. Reference geometry remains separate.
mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True);set_route_sky_766(290,'dusk',True);bpy.app.driver_namespace['apply_selected_923']('dusk');s.render.use_persistent_data=False;s.cycles.use_denoising=False;s.cycles.samples=12;s.cycles.adaptive_threshold=.06;s.render.resolution_x=768;s.render.resolution_y=576;s.render.resolution_percentage=100
print('1582 new ground',len(vertices),len(faces),'cut',cutCount,cutArea,flush=True)
rows=[];cases=[('seam-walk-dusk',10.,True),('mid-walk-5cm-dusk',150.,False),('mid-walk-2p5cm-dusk',150.,True),('stair-guard-dusk',215.,True),('ferry-approach-dusk',295.,True)];keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else [z[0]for z in cases]
for key,sta,ishigh in cases:
 if key not in keys:continue
 tex.inputs[0].default_value=float(ishigh);alph.inputs[0].default_value=float(ishigh);c=pt(sta);y0=float(np.interp(sta,ST,YY));C0=np.array([c[0],y0+1.65,c[1]]);target=pt(min(sta+12,SS[-1]));fw=np.array([target[0]-c[0],-.12,target[1]-c[1]])
 if key=='stair-guard-dusk':fw=np.array([origin[0]-c[0],-.41,origin[1]-c[1]])
 fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(78)/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000;s.render.filepath=str(O/(key+'.png'));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);row={'case':key,'actualRender':True,'stationM':sta,'cameraWorldM':C0.tolist(),'texelPitchM':.025 if ishigh else .05,'seconds':time.time()-t,'oldSeamFacesRemoved':len(drop),'newGroundTriangles':len(faces),'sourceStairCutTriangleCount':cutCount,'stairCutAreaM2':cutArea,'limits':'Actual candidate extended ground at normal eye height. Ground chart width not walkability, nearby foliage/buildings and rail mostly incomplete, old legacy scene city context. Notch and guard source constraints only, descending flight not verified or included.'};rows.append(row);(O/'report-1582-public.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
