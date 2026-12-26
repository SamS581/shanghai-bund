"""Actual physical leaves within independently depth-supported canopy hull.
Separate leaf-only and opt-in small cores + inferred main stem. No full crown
completion, no surveyed trunks, no pathway changes."""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-mature-canopy-candidate';O=J/'signal-mature-canopy-smooth-render-1732';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera;dg=bpy.context.evaluated_depsgraph_get();g=json.load(open(A/'mature-canopy-detail-public.json'))
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
mats=[]
for row in g['materials']:
 m=bpy.data.materials.new('1729 source-informed '+row['name']);m.use_nodes=True;n=m.node_tree.nodes;l=m.node_tree.links;b=next(n for n in n if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*row['rgb'],1);b.inputs['Roughness'].default_value=row['roughness'];b.inputs['Subsurface Weight'].default_value=.035;b.inputs['Sheen Weight'].default_value=.08
 # subtle leaf transmission, not a fully emissive foliage surface
 tr=n.new('ShaderNodeBsdfTranslucent');tr.inputs['Color'].default_value=(*np.minimum(np.array(row['rgb'])*1.25,1),1);mix=n.new('ShaderNodeMixShader');mix.inputs[0].default_value=.10;l.new(b.outputs[0],mix.inputs[1]);l.new(tr.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],n.get('Material Output').inputs[0]);mats.append(m)
def mesh(name,verts,faces,mi,materials):
 v=np.asarray(verts,dtype=np.float32)[:,[0,2,1]]*[1,-1,1];f=np.asarray(faces,np.int32);m=bpy.data.meshes.new(name)
 # Use bulk array writes rather than constructing millions of Python tuples.
 try:
  m.vertices.add(len(v));m.vertices.foreach_set('co',v.astype(np.float32).ravel());m.loops.add(len(f)*3);m.loops.foreach_set('vertex_index',f.ravel());m.polygons.add(len(f));m.polygons.foreach_set('loop_start',np.arange(0,len(f)*3,3,dtype=np.int32));m.polygons.foreach_set('loop_total',np.full(len(f),3,dtype=np.int32));m.update(calc_edges=True)
 except Exception:
  bpy.data.meshes.remove(m);m=bpy.data.meshes.new(name);m.from_pydata(v.tolist(),[],f.tolist());m.update()

 for ma in materials:m.materials.append(ma)
 m.polygons.foreach_set('material_index',np.asarray(mi,np.int32));o=bpy.data.objects.new(name,m);s.collection.objects.link(o);return o
def imp(name,p,major=True):
 a=np.load(p);v=a['V'];f=a['F'];mi=a['M'];# minor component is separate and can be evaluated separately
 cen=v[f].mean(1);m=cen[:,2]<448. if major else cen[:,2]>=448.;ff=f[m];selected,inv=np.unique(ff,return_inverse=True)
 if not len(selected):return None
 return mesh(name,v[selected],inv.reshape(-1,3),mi[m],mats)
leafMain=imp('1729 main measured canopy physical leaves',A/'mature-canopy-detailed-leaves-unselected.npz',True);leafMinor=imp('1729 minor measured canopy physical leaves',A/'mature-canopy-detailed-leaves-unselected.npz',False);coreMain=imp('1732 main source-supported continuous inner foliage',A/'mature-canopy-smooth-core-component1-unselected.npz',True);coreMinor=imp('1732 minor source-supported continuous inner foliage',A/'mature-canopy-smooth-core-component2-unselected.npz',False);objs=[o for o in (leafMain,leafMinor,coreMain,coreMinor)if o is not None]
# Separate optional inferred physical support at main component lowest voxel median, outside mapped paved polygon according to audit.
rep={'limits':'Actual supported foliage leaves plus continuous irregular inner core restricted to accepted union and >=4-view voxels; removes grid gaps without expanding support. Actual root location unknown: single main stem and small soil pad inferred solely for visual coherence at main lowest median outside OSM mapped paved polygon, 21.9m from road centerline; existing lower road shader is likely overextended, no claim of actual bed footprint. Minor component has no trunk. No route changes.','meshCounts':{o.name:{'verts':len(o.data.vertices),'triangles':len(o.data.polygons)}for o in objs},'estimatedSupport':None,'actualViews':[]}
def low(x,z):
 hit,p,n,i,o,T=s.ray_cast(dg,w([x,.2,z]),Vector((0,0,-1)),distance=12)
 if not hit:return None
 mt=o.data.materials[o.data.polygons[i].material_index].name if o.type=='MESH' else 'unknown'
 return float(p.z),o.name,mt
rootxz=g['components'][0]['horizontalBottomMedianXZ'];rr=low(*rootxz);stem=None;soilpad=None
# Source-map audit excludes actual mapped road centerline and pedestrian polygon at this main root candidate; current procedural material may misclassify lower terrain.
if rr and not ('water' in rr[2].lower()):
 y,ob,mt=rr;P=np.load(A/'mature-canopy-supported-voxels-private.npz')['P'];main=P[P[:,2]<448];root=np.array([rootxz[0],y,rootxz[1]]);fork=np.array([rootxz[0]-.2,1.3,rootxz[1]-.1])
 # Four conservative low branch anchors chosen from accepted voxel centres near the same root.
 lowv=main[(main[:,1]<4.2)&(np.linalg.norm(main[:,[0,2]]-rootxz,axis=1)<4.0)]
 if len(lowv):
  vx=[];fx=[];mx=[]
  bark=bpy.data.materials.new('1729 inferred natural bark support');bark.diffuse_color=(.075,.047,.024,1);bark.use_nodes=True;bb=next(n for n in bark.node_tree.nodes if n.type=='BSDF_PRINCIPLED');bb.inputs['Base Color'].default_value=(.075,.047,.024,1);bb.inputs['Roughness'].default_value=.91
  def branch(a,b,r0,r1):
   a=np.array(a);b=np.array(b);d=b-a;d=d/np.linalg.norm(d);u=np.cross(d,[1,0,0]);u=u/np.linalg.norm(u);v=np.cross(d,u);st=len(vx);N=12
   for c,r in [(a,r0),(b,r1)]:
    for i in range(N):q=2*np.pi*i/N;vx.append(c+r*(np.cos(q)*u+np.sin(q)*v))
   for i in range(N):
    j=(i+1)%N;fx.extend([(st+i,st+j,st+N+j),(st+i,st+N+j,st+N+i)]);mx.extend([0,0])
   # small capped ends
   for i in range(1,N-1):fx.extend([(st,st+i+1,st+i),(st+N,st+N+i,st+N+i+1)]);mx.extend([0,0])
  branch(root,fork,.24,.13)
  targets=[]
  for theta in [0,np.pi/2,np.pi,1.5*np.pi]:
   direction=np.array([np.cos(theta),np.sin(theta)]);score=(lowv[:,[0,2]]-rootxz)@direction+.15*lowv[:,1];p=lowv[np.argmax(score)]
   targets.append(p.tolist());branch(fork,p,.08,.025)
  stem=mesh('1732 OPTIONAL inferred main supporting stem and forks',vx,fx,mx,[bark])
  # Procedural small, low-profile soil patch to avoid embedding inferred root in visibly erroneous broad asphalt overlay.
  soil=bpy.data.materials.new('1732 inferred unclassified ground soil');soil.use_nodes=True;sb=next(n for n in soil.node_tree.nodes if n.type=='BSDF_PRINCIPLED');sb.inputs['Base Color'].default_value=(.085,.058,.032,1);sb.inputs['Roughness'].default_value=.93
  v0=[root+[0,.02,0]];f0=[]
  for i in range(24):
   t=2*np.pi*i/24;v0.append(root+[1.05*np.cos(t),.02,1.05*np.sin(t)])
  for i in range(24):f0.append((0,1+(i+1)%24,1+i))
  soilpad=mesh('1732 OPTIONAL inferred small ground patch under main stem',v0,f0,[0]*24,[soil]);rep['estimatedSupport']={'rootXZ':rootxz,'groundY':y,'groundObject':ob,'groundMaterial':mt,'anchorsInAcceptedVoxels':targets,'note':'Estimated support and 1.05m radius soil patch only, not a measured trunk or planting bed. Map excludes road centerline (21.9m) and paved polygon at this main location, current rendered road overlay is unverified. Minor component has no support.'}
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True;cam.data.shift_x=cam.data.shift_y=0
def look(C,T,W,H,F,crop=None):
 cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*F/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=bool(crop);s.render.use_crop_to_border=bool(crop)
 if crop:
  x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def state(mode):
 for o in objs:o.hide_render=True
 if stem:stem.hide_render=True
 if soilpad:soilpad.hide_render=True
 if mode=='none':return
 leafMain.hide_render=False;leafMinor.hide_render=False
 if mode in ('dense','dense-main'):coreMain.hide_render=False;coreMinor.hide_render=False
 if mode=='dense-main':leafMinor.hide_render=True;coreMinor.hide_render=True
 if mode in ('dense','dense-main') and stem:stem.hide_render=False
 if mode in ('dense','dense-main') and soilpad:soilpad.hide_render=False
def render(label,mode,crop):
 s.render.filepath=str(O/(label+'-'+mode+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'mode':mode,'cropXYXY':crop,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'mature-canopy-render-public.json').write_text(json.dumps(rep,indent=2))
rows={r['id']:r for r in json.load(open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private/journey-registered-poses-1505-private.json'))};R=rows['2248926842645933'];assert R['role']=='appearance-reserve';Ca=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
crop=(510,375,790,480);look(R['candidateCameraLocalM'],[153,16,500],800,650,410,crop)
for mode in ('dense','dense-main'):state(mode);render('reserve2',mode,crop)
# The fixed camera69 crop conservatively encloses the candidate source mask; evaluate geometry support in independent source frame.
crop69=(390,295,575,395);look(Ca[69],[153,16,500],750,550,430,crop69)
for mode in ('dense','dense-main'):state(mode);render('reserve69',mode,crop69)
# Actual walking height independent of captured survey camera.
q=json.load(open(J/'signal-lantern-render-1712/lantern-render-public.json'))['cameras'][1];look(q['xyz'],[117,6,440],900,600,520,None);state('dense-main');render('upper-walk','dense-main',None)
state('dense-main');s.render.use_border=False;s.render.use_crop_to_border=False;bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-mature-canopy-smooth-candidate-1732.blend'))
