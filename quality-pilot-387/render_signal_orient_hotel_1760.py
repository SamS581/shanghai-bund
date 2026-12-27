"""Mapped Oriental Hotel physical exterior and Huarong context. Actual whole-photo reserves."""
import bpy,numpy as np,json,time,runpy,bmesh
from pathlib import Path
from mathutils import Vector
from mathutils.geometry import tessellate_polygon
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-bund-soho-context-candidate';B=J/'signal-south-orient-hotel-1759';O=J/'signal-orient-render-1760';AT=J/'signal-orient-atlas-1760';O.mkdir(exist_ok=True)
ag=json.load(open(B/'orient-context-public.json'));fit=json.load(open(B/'orient-fit-refined-public.json'));atlas=json.load(open(AT/'orient-atlas-public.json'));plan=json.load(open(A/'comparison-camera-plan.json'))
# Predeclared based on reserved whole photographs before candidate geometry.
masks={'1778329123243485':[(600,75),(600,40),(626,12),(645,0),(800,0),(822,22),(823,160),(780,175),(725,188),(704,173),(658,198),(602,196)],'4152828981687626':[(606,47),(612,7),(631,0),(870,0),(867,120),(844,137),(819,166),(798,161),(760,163),(746,147),(710,149),(665,149),(617,165),(607,155)]}
crop=[490,0,890,255]
rep={'limits':'Mapped nonconvex footprint and source-shared roof plane. Architect C.Y. Lee states 76.5 m and 19F for 2008 facade refurbishment. Ground samples 44/44 hit mapped terrain, no active building overlap; no deletions. Mapped podium retained, upper visible walls refitted from 4 native sources and fixed three source-supported atlases. No reserve colors.','actualViews':[],'globalStaticPolygons':masks,'cropXYXY':crop,'candidateBase':'CP879 unselected conditional-cornice Huarong'}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def configure():
 global s,c
 s=bpy.context.scene;c=s.camera
 s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
configure()
def look(q):
 c.location=w(q['camera_xyz']);c.rotation_euler=(w(q['target_xyz'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['resolution'];c.data.lens=36*q['focal_px']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(lab):
 fp=O/(lab+'.png');s.render.filepath=str(fp);t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-t});(O/'orient-render-public.json').write_text(json.dumps(rep,indent=2))
for k in masks:
 import shutil
 shutil.copyfile(J/'signal-orient-render-1759'/(k+'-physical.png'),O/(k+'-baseline.png'))
bpy.ops.wm.open_mainfile(filepath=str(J/'signal-huarong-render-1758/signal-dusk-huarong-1758.blend'));configure()
coverage=json.load(open(B/'orient-coverage-audit-private.json'));assert len(coverage)==44 and all(x['hit']=='1656 continuous graded mapped terrain' and -4<x['y']<-3 for x in coverage)
P=np.asarray(ag['actual_polygon_xz']);ground=float(np.median([x['y']for x in coverage]));cornice=fit['corniceSharedPlane']['heightY'];roof=fit['roofSharedPlane']['heightY'];assert 70<roof<77 and 60<cornice<67
V=[];F=[];M=[]
def v3(xz,y):return np.array([xz[0],y,xz[1]])
def face(q,mat,normal=None):
 q=np.array(q);off=len(V)
 if normal is not None and np.cross(q[1]-q[0],q[2]-q[0])@normal<0:q=q[::-1]
 V.extend(q.tolist())
 for i in range(1,len(q)-1):F.append([off,off+i,off+i+1]);M.append(mat)
def box(o,du,dv,dz,mat):
 o,du,dv,dz=map(np.asarray,(o,du,dv,dz));vv=np.array([o+du*i+dv*j+dz*k for k in (0,1)for j in (0,1)for i in (0,1)]);ce=vv.mean(0)
 for q in [(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)]:z=vv[list(q)];face(z,mat,z.mean(0)-ce)
def prism(poly,z0,z1,mat,capmat=None):
 # Tessellate nonconvex footprint rather than filling its recess with a rectangular proxy.
 va=[v3(x,z0)for x in poly];vb=[v3(x,z1)for x in poly]
 for tri in tessellate_polygon([[w(x)for x in vb]]):
  # Blender tessellation yields sequence indices in current build; support vector convention as well.
  if isinstance(tri[0],int):q=[vb[i]for i in tri]
  else:q=[[x.x,x.z,-x.y]for x in tri]
  face(q,mat if capmat is None else capmat,[0,1,0])
 sign=np.sign(np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1)))
 for i,(a,b) in enumerate(zip(poly,np.roll(poly,-1,axis=0))):
  ee=b-a;nn=np.array([ee[1],-ee[0]])*sign;face([va[i],va[(i+1)%len(poly)],vb[(i+1)%len(poly)],vb[i]],mat,v3(nn,0))
  yield a,b,nn/np.linalg.norm(nn)
def edgebox(a,e,n,x,y,ln,h,depth,mi,offset=.015):box(v3(a+e*x+n*offset,y),v3(e*ln,0),v3(n*depth,0),[0,h,0],mi)
# Main footprint with actual chamfered corner and multiple rear setbacks.
baseP=P.copy();list(prism(baseP,ground,ground+9.5,0,4));P=np.asarray(atlas['upperPolygonXZ']);edges=list(prism(P,ground+9.45,cornice-.45,0,4));center=P.mean(0)
# Window pattern from training image: narrow receded glass bays, separated by stone jambs.
# Use 15 main rows (upper 2 rows taller, some hidden behind trees), crown separately.
for i,(a,b,n) in enumerate(edges):
 e=b-a;L=np.linalg.norm(e);e/=L
 for z,h,dep in [(ground+5,.45,.18),(ground+10,.5,.22),(cornice-13.5,.43,.32),(cornice-1.4,.65,.58),(cornice-.48,.55,.75)]:
  edgebox(a,e,n,0,z,L,h,dep,1)
 # Actual frontage long visible P11->0 approximately 9 bays, side P9->10 about 4 bays.
 num=max(1,round(L/3.35));bay=L/num
 for k in range(num):
  start=k*bay
  for j,y in enumerate(np.linspace(ground+10.1,cornice-15.6,12)):
   ww=bay*.53;hh=2.12;mi=3 if (k+3*j+i)%11 else 6
   edgebox(a,e,n,start+(bay-ww)/2,y,ww,hh,.055,mi,.035)
   edgebox(a,e,n,start+(bay-ww)/2-.13,y-.12,ww+.26,.15,.15,1,.045)
   edgebox(a,e,n,start+(bay-ww)/2-.13,y+hh,ww+.26,.14,.13,1,.045)
   edgebox(a,e,n,start+(bay-ww)/2-.1,y,.12,hh,.12,1,.045)
   edgebox(a,e,n,start+(bay+ww)/2,y,.12,hh,.12,1,.045)
   # narrow dark mullion creating two stacked panes
   edgebox(a,e,n,start+(bay-ww)/2,y+.62*hh,ww,.07,.07,2,.10)
  # tall upper floor above projecting cornice
  edgebox(a,e,n,start+.24*bay,cornice-12.8,.52*bay,7.8,.055,3,.03)
  edgebox(a,e,n,start+.17*bay,cornice-13.0,.66*bay,.24,.2,1,.04)
  edgebox(a,e,n,start+.17*bay,cornice-4.8,.66*bay,.23,.2,1,.04)
 for y in np.linspace(ground+8,cornice-14.5,13):edgebox(a,e,n,0,y,L,.07,.032,2,.008)
# Roof outline: visible four corners constrained to joint roof plane, remainder inferred by inset of mapped shape.
Q=center+.86*(P-center)
for idx,name in [(9,'roof_south_tip'),(10,'roof_corner_bend'),(11,'roof_front_corner'),(0,'roof_north_tip')]:
 Q[idx]=np.array(fit['roofSharedPlane']['features'][name]['worldXYZ'])[[0,2]]
# Upper colonnade sits just inside projecting roof outline (source visibly shaded glass and luminous signs).
Qc=Q.mean(0);upper=Qc+.92*(Q-Qc);topEdges=list(prism(upper,cornice,roof-.8,3,4))
for i,(a,b,n) in enumerate(topEdges):
 e=b-a;L=np.linalg.norm(e);e/=L;num=max(1,round(L/3.4));bay=L/num
 for k in range(num+1):
  x=min(k*bay,L-.2);edgebox(a,e,n,x,cornice+.35,.42,roof-cornice-1.33,.25,0,.02)
 for k in range(num):
  if (k+i)%4==1:edgebox(a,e,n,k*bay+.32*bay,roof-2.65,.36*bay,.85,.06,6,.06)
 edgebox(a,e,n,0,cornice+.15,L,.32,.45,1)
list(prism(Q,roof-.75,roof,0,4))
# trim darker underside and projecting parapet.
for a,b in zip(Q,np.roll(Q,-1,axis=0)):
 e=b-a;L=np.linalg.norm(e);e/=L;n=np.array([e[1],-e[0]]);n*=np.sign(np.sum(Q[:,0]*np.roll(Q[:,1],-1)-Q[:,1]*np.roll(Q[:,0],-1)));edgebox(a,e,n,0,roof-.85,L,.16,.12,2)
def pm(name,rgb,rough,metal,em=None):
 m=bpy.data.materials.new('1759 Oriental Hotel '+name);m.use_nodes=True;b=next(x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if em:b.inputs['Emission Color'].default_value=(*em,1);b.inputs['Emission Strength'].default_value=.55
 return m
mats=[pm('pale stone',[.51,.44,.36],.78,0),pm('carved stone trim',[.60,.53,.45],.66,0),pm('fine dark joint',[.26,.23,.20],.65,0),pm('warm gray glass',[.11,.125,.13],.24,.18),pm('roof slab',[.16,.15,.14],.7,0),pm('stone recess',[.31,.28,.25],.7,0),pm('muted room lamps',[.38,.29,.17],.35,.1,[.68,.49,.25])]
me=bpy.data.meshes.new('1759 Oriental Hotel native geometry constrained exterior');me.from_pydata([tuple(w(x))for x in V],[],F);me.update()
for m in mats:me.materials.append(m)
for q,mi in zip(me.polygons,M):q.material_index=mi
ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob);rep['physicalTriangles']=len(F);rep['groundY']=ground;rep['roofY']=roof;rep['corniceY']=cornice;rep['actualFootprintXZ']=baseP.tolist();rep['upperPhotoConstrainedXZ']=P.tolist();rep['fittedRoofXZ']=Q.tolist()
for k in masks:look(plan[k]);render(k+'-physical')
# Add fixed world upper photo surfaces, not a viewer-facing projection. Additional .14m
# offset covers tiny synthetic jambs and preserves actual projecting cornice.
for item in atlas['wallAtlases']:
 q=np.array(item['quadXYZ']);edge=q[1]-q[0];n=np.array([edge[2],0,-edge[0]]);n/=np.linalg.norm(n);mid=q.mean(0);outward=mid-np.array([P.mean(0)[0],mid[1],P.mean(0)[1]])
 if n@outward<0:n=-n
 q+=n*.14
 mesh=bpy.data.meshes.new('1760 fixed supported hotel wall '+str(item['edge']));mesh.from_pydata([tuple(w(x))for x in q],[],[(0,1,2,3)]);mesh.update()
 uv=mesh.uv_layers.new(name='fixed upper-wall UV');uv.data.foreach_set('uv',np.asarray([(0,0),(1,0),(1,1),(0,1)],np.float32).ravel())
 mat=bpy.data.materials.new(mesh.name);mat.use_nodes=True;nd=mat.node_tree.nodes;nd.clear();lk=mat.node_tree.links
 tex=nd.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(AT/item['texturePrivateFile']));tex.image.pack();tex.interpolation='Linear';tex.extension='CLIP'
 tr=nd.new('ShaderNodeBsdfTransparent');em=nd.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;lk.new(tex.outputs['Color'],em.inputs['Color']);mix=nd.new('ShaderNodeMixShader');lk.new(tex.outputs['Alpha'],mix.inputs[0]);lk.new(tr.outputs[0],mix.inputs[1]);lk.new(em.outputs[0],mix.inputs[2]);out=nd.new('ShaderNodeOutputMaterial');lk.new(mix.outputs[0],out.inputs['Surface']);mat.cycles.emission_sampling='NONE';mesh.materials.append(mat)
 ob=bpy.data.objects.new(mesh.name,mesh);s.collection.objects.link(ob);ob.visible_shadow=False;ob.visible_diffuse=False;ob.visible_glossy=False
rep['fixedAtlasTexels']=sum(q['supportedTexels']for q in atlas['wallAtlases'])
for k in masks:look(plan[k]);render(k+'-atlas')
s.render.use_border=False;s.render.use_crop_to_border=False;v=json.load(open(J/'signal-lantern-render-1712/lantern-render-public.json'))['cameras'][0];C0=np.array(v['xyz']);T=C0.copy();T[[0,2]]+=np.array([.4817454,.8763112])*20;T[1]+=.4;c.location=w(C0);c.rotation_euler=(w(T)-c.location).to_track_quat('-Z','Y').to_euler();c.data.lens=36*520/900;s.render.resolution_x=900;s.render.resolution_y=600;render('actual-southwalk');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-orient-huarong-1760.blend'))
