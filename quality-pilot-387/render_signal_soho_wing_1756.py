"""Source-constrained physical wing and fixed upper-wall texture, two actual held-out crops."""
import bpy,numpy as np,json,time,runpy,bmesh
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-bund-soho-context-candidate';B=J/'signal-soho-wing-1756';O=J/'signal-soho-wing-render-1756';O.mkdir(exist_ok=True)
s=bpy.context.scene;c=s.camera;ag=json.load(open(B/'wing-height-fit-public.json'));ta=json.load(open(B/'wing-atlas-public.json'));plan=json.load(open(A/'comparison-camera-plan.json'))
masks={'1778329123243485':[(461,195),(528,195),(525,208),(514,216),(501,218),(497,242),(464,243)],'4152828981687626':[(458,192),(510,192),(506,207),(499,214),(487,217),(487,237),(459,237)]};crop=[430,175,565,265]
res=runpy.run_path(str(B/'isolate_wing_proxy.py'))['result'];assert res['status']=='unique exact disconnected proxy';assert len(res['face_indices'])==10
rep={'limits':'Mapped footprint, source-fitted 68.38m front height; rear setbacks and material approximate. Fixed source-trained partial upper front wall, no reserve colors.','isolatedFaces':10,'actualViews':[],'globalStaticPolygons':masks,'cropXYXY':crop}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(q):
 c.location=w(q['camera_xyz']);c.rotation_euler=(w(q['target_xyz'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['resolution'];c.data.lens=36*q['focal_px']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(lab):
 fp=O/(lab+'.png');s.render.filepath=str(fp);t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-t});(O/'wing-render-public.json').write_text(json.dumps(rep,indent=2))
for k in masks:look(plan[k]);render(k+'-baseline')
p=bpy.data.objects[res['object']];assert p.type=='MESH'
if p.data.users>1:p.data=p.data.copy()
bm=bmesh.new();bm.from_mesh(p.data);bm.faces.ensure_lookup_table();before=len(bm.faces);bmesh.ops.delete(bm,geom=[bm.faces[i]for i in res['face_indices']],context='FACES_ONLY');assert len(bm.faces)==before-10;bm.to_mesh(p.data);bm.free();p.data.update()
P=np.array(ag['conditional_fit']['fitted_polygon_xz']);ground=ag['conditional_fit']['baseY'];roof=ag['conditional_fit']['roofY'];a,b=P[3],P[0];e=b-a;L=np.linalg.norm(e);u=e/L;n=(a+b)/2-P.mean(0);n-=u*(u@n);n/=np.linalg.norm(n);dep=float(np.linalg.norm(P[3]-P[2]))
V=[];F=[];M=[]
def box(o,du,dv,dz,mat):
 off=len(V);o,du,dv,dz=map(np.asarray,(o,du,dv,dz));v=np.array([o+du*i+dv*j+dz*k for k in (0,1)for j in (0,1)for i in (0,1)]);V.extend(v.tolist());ce=v.mean(0)
 for q in [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]:
  for f in [(q[0],q[1],q[2]),(q[0],q[2],q[3])]:
   z=v[list(f)];nr=np.cross(z[1]-z[0],z[2]-z[0]);f=f if nr@(z.mean(0)-ce)>0 else(f[0],f[2],f[1]);F.append([off+i for i in f]);M.append(mat)
def v3(xz,y):return np.array([xz[0],y,xz[1]])
splits=[0.,9.,22.,dep];tops=[roof,roof-2.4,roof-6.8]
for i in range(3):
 st=a-splits[i]*n;box(v3(st,ground),v3(e,0),v3(-(splits[i+1]-splits[i])*n,0),[0,tops[i]-ground,0],1)
def strip(x,z,width,h,depth,mat,offset=.02):
 box(v3(a+u*x+n*offset,z),v3(u*width,0),v3(n*depth,0),[0,h,0],mat)
strip(0,roof-4.3,L,4.3,.28,0);strip(0,roof-17.4,L,4.8,.25,0);strip(0,roof-27.5,L,4.2,.24,0);strip(0,ground,L,4.6,.22,0)
for x in np.linspace(.4,L-.65,23):strip(x,roof-12.6,.45,8.3,.28,0)
for x in np.linspace(.0,L-1.05,12):strip(x,ground+4.6,1.05,roof-ground-22.,.26,0)
for z in np.arange(ground+8,roof-28,4.1):strip(0,z,L,.42,.20,2,.035)
strip(0,roof-4.3,1.0,4.3,.28,0);strip(L-1.,roof-4.3,1.,4.3,.28,0)
for i,(st,en) in enumerate(zip(P,np.roll(P,-1,axis=0))):
 if i==3:continue
 ee=en-st;ll=np.linalg.norm(ee);uu=ee/ll;nn=(st+en)/2-P.mean(0);nn-=uu*(nn@uu);nn/=np.linalg.norm(nn);zt=roof-6.8 if i==1 else roof-8.
 for x in np.linspace(.25,ll-.6,max(4,round(ll/4.5))):box(v3(st+uu*x+nn*.025,ground+5),v3(uu*.42,0),v3(nn*.16,0),[0,zt-ground-8,0],0)
def pm(name,rgb,rough,metal):
 m=bpy.data.materials.new('1756 wing '+name);m.use_nodes=True;b=next(x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
mats=[pm('pale stone',[.54,.50,.45],.7,0),pm('smoky muted glass',[.25,.24,.23],.32,.10),pm('stone spandrel',[.40,.38,.35],.58,0)]
me=bpy.data.meshes.new('1756 source constrained lower SOHO wing');me.from_pydata([tuple(w(x))for x in V],[],F);me.update()
for m in mats:me.materials.append(m)
for q,mi in zip(me.polygons,M):q.material_index=mi
ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob);rep['physicalTriangles']=len(F);rep['depthSlabsM']=splits;rep['roofY']=tops
me2=bpy.data.meshes.new('1756 SOHO wing observed upper wall');me2.from_pydata([tuple(w(v))for v in ta['worldQuadXYZ']],[],[(0,1,2,3)]);me2.update();uv=me2.uv_layers.new(name='fixed front UV');uv.data.foreach_set('uv',np.asarray([(0,0),(1,0),(1,1),(0,1)],np.float32).ravel())
mat=bpy.data.materials.new('1756 private source-supported wing radiance');mat.use_nodes=True;nd=mat.node_tree.nodes;nd.clear();lk=mat.node_tree.links;tex=nd.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(B/'wing-front-wall-private.png'));tex.image.pack();tex.interpolation='Linear';tex.extension='CLIP';tr=nd.new('ShaderNodeBsdfTransparent');em=nd.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;lk.new(tex.outputs['Color'],em.inputs['Color']);mix=nd.new('ShaderNodeMixShader');lk.new(tex.outputs['Alpha'],mix.inputs[0]);lk.new(tr.outputs[0],mix.inputs[1]);lk.new(em.outputs[0],mix.inputs[2]);out=nd.new('ShaderNodeOutputMaterial');lk.new(mix.outputs[0],out.inputs['Surface']);mat.cycles.emission_sampling='NONE';me2.materials.append(mat);wall=bpy.data.objects.new(me2.name,me2);s.collection.objects.link(wall);wall.visible_shadow=False;wall.visible_diffuse=False;wall.visible_glossy=False
for label,active in [('physical',False),('atlas',True)]:
 wall.hide_render=not active
 for k in masks:look(plan[k]);render(k+'-'+label)
s.render.use_border=False;s.render.use_crop_to_border=False;v=json.load(open(J/'signal-lantern-render-1712/lantern-render-public.json'))['cameras'][0];C0=np.array(v['xyz']);T=C0.copy();T[[0,2]]+=np.array([.4817454,.8763112])*20;T[1]+=.4;c.location=w(C0);c.rotation_euler=(w(T)-c.location).to_track_quat('-Z','Y').to_euler();c.data.lens=36*520/900;s.render.resolution_x=900;s.render.resolution_y=600;render('actual-southwalk');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-soho-wing-1756.blend'))
