"""Render two physically rooted, measured-envelope roadside trees against independent native views."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';B=J/'signal-south-rooted-trees-1765';A=J/'signal-south-roadside-wide-1762';O=J/'signal-south-rooted-render-1765';O.mkdir(exist_ok=True)
a=json.load(open(A/'foliage-camera-public.json'));cams={x['row']:x for x in a['views']};t=json.load(open(B/'south-rooted-trees-public.json'))
s=bpy.context.scene;c=s.camera
crop=[350,180,680,610];res=[69,70];rep={'limits':'Two modeled trees, source-aligned stem axes, actual supported core and separately inferred bounded visual-hull canopy, terrain grade audited. Leaves and branching inferred. Independent local native reserve projections, static foliage color only. No change to navigation.','cropXYXY':crop,'localReserves':res,'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(i):
 q=cams[i];C=np.array(q['C']);T=np.array(q['target']);c.location=w(C);c.rotation_euler=(w(T)-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(lab):
 s.render.filepath=str(O/(lab+'.png'));tt=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-tt});(O/'rooted-render-public.json').write_text(json.dumps(rep,indent=2))
for i in res:
 import shutil
 shutil.copyfile(J/'signal-south-rooted-render-1763'/(str(i)+'-baseline.png'),O/(str(i)+'-baseline.png'))
rng=np.random.default_rng(1763)
def mat(name,rgb,rough=.76):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;return m
bark=[mat('1763 plane tree bark pale gray',[.29,.25,.20]),mat('1763 bark charcoal patches',[.09,.085,.073]),mat('1763 bark warm cream patches',[.43,.37,.29])]
def mesh(name,V,F,M,mats):
 me=bpy.data.meshes.new(name);me.from_pydata([tuple(w(x))for x in V],[],F);me.update()
 for m in mats:me.materials.append(m)
 for q,mi in zip(me.polygons,M):q.material_index=int(mi)
 obj=bpy.data.objects.new(name,me);s.collection.objects.link(obj);return obj
def limb(a,b,r1,r2,V,F,M,n=8):
 a=np.asarray(a);b=np.asarray(b);d=b-a;L=np.linalg.norm(d)
 if L<.03:return
 u=d/L;v=np.cross(u,[0,1,0]if abs(u[1])<.95 else[1,0,0]);v/=np.linalg.norm(v);z=np.cross(u,v);off=len(V)
 for p,r in [(a,r1),(b,r2)]:
  for k in range(n):
   ang=2*np.pi*k/n;V.append((p+r*(np.cos(ang)*v+np.sin(ang)*z)).tolist())
 for k in range(n):
  F.append([off+k,off+(k+1)%n,off+n+(k+1)%n,off+n+k]);M.append(int(rng.choice(3,p=[.62,.19,.19])))
def srgb(x):x=np.asarray(x);return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
for tree in t['treeRecords']:
 name=tree['name'];D=np.load(B/tree['leafSupportPrivateFile']);P=D['P'];root=np.asarray(tree['forkApproxXYZ']);ground=root.copy();ground[1]=tree['groundY']-.08
 # Rooted taper up to visible fork; irregular white-gray plane-tree-like branching, not species identification.
 V=[];F=[];M=[];mid=ground+.55*(root-ground);mid[0]+=.08
 limb(ground,mid,.24,.19,V,F,M,12);limb(mid,root,.19,.15,V,F,M,12)
 # Use angular bins of real measured foliage volume, so branches connect to supported crown.
 radial=P-root;theta=np.arctan2(radial[:,2],radial[:,0]);branches=0
 for k in range(8):
  lo=-np.pi+k*2*np.pi/8;hi=lo+2*np.pi/8;q=P[(theta>=lo)&(theta<hi)]
  if len(q)<12:continue
  pt=np.percentile(q,55,axis=0);joint=root+.48*(pt-root);joint[1]=max(joint[1],root[1]+1.3)
  limb(root,joint,.11,.065,V,F,M,9);limb(joint,pt,.065,.027,V,F,M,8);branches+=1
  for j in range(4):
   p2=q[rng.integers(len(q))];limb(joint+.6*(pt-joint),p2,.027,.008,V,F,M,6)
 mesh('1763 south rooted tree '+name+' branching',V,F,M,bark)
 # A supported voxel is not a solid cube: use small independent elongated folded leaf surfaces
 # within each voxel, random three-dimensional orientation and source-constrained tonal range.
 palette=np.asarray(D['paletteSRGB']);leafm=[]
 for k,col in enumerate(palette):
  # Source colors are dusk radiance, not reflectance; avoid applying darkness twice.
  lin=np.clip(srgb(col)*4.4+np.array([.014,.035,.008]),.009,.28);leafm.append(mat(f'1763 tree {name} leaf tone {k}',lin.tolist(),.69))
 V=[];F=[];M=[];leafcount=0;original=int(D['originalSupportCount'])
 for vi,q in enumerate(P):
  N=70 if vi<original else 24;leafcount+=N
  for n in range(N):
   center=q+rng.uniform(-.25,.25,3);ax=rng.normal(size=3);ax/=np.linalg.norm(ax);side=np.cross(ax,rng.normal(size=3));side/=np.linalg.norm(side);normal=np.cross(ax,side)
   length=rng.uniform(.12,.25);width=rng.uniform(.055,.12);off=len(V)
   V.extend([(center-ax*length/2).tolist(),(center-side*width/2).tolist(),(center+normal*width*.13).tolist(),(center+side*width/2).tolist(),(center+ax*length/2).tolist()])
   F.extend([[off,off+1,off+2],[off,off+2,off+3],[off+1,off+4,off+2],[off+2,off+4,off+3]]);mi=int(rng.choice(5,p=[.12,.23,.30,.23,.12]));M.extend([mi]*4)
 mesh('1763 south rooted tree '+name+' supported leaves',V,F,M,leafm)
 rep.setdefault('treeGeometry',[]).append({'name':name,'leafSurfaces':leafcount,'measuredCoreCells':original,'inferredCells':len(P)-original,'leafTriangles':len(F),'branches':branches,'groundY':float(ground[1]),'forkApproxXYZ':root.tolist()})
# Narrow ground cover strip inferred from adjacent photographed roadside planting.
roots=np.array([q['forkApproxXYZ']for q in t['treeRecords']]);a,b=roots[:,[0,2]];u=b-a;L=np.linalg.norm(u);u/=L;n=np.array([-u[1],u[0]])
ground=float(np.mean([q['groundY']for q in t['treeRecords']]))
V=[];F=[];M=[]
for width,matid,h in [(1.35,0,.12),(1.1,1,.145)]:
 p0=a-u*1.0-n*width/2;p1=b+u*1.0-n*width/2;p2=b+u*1.0+n*width/2;p3=a-u*1.0+n*width/2;off=len(V)
 V.extend([[q[0],ground+h,q[1]]for q in [p0,p1,p2,p3]]);F.append([off,off+1,off+2,off+3]);M.append(matid)
mesh('1765 inferred narrow planted strip',V,F,M,[mat('1765 approximate pale curb',[.24,.21,.18]),mat('1765 low soil and groundcover',[.06,.11,.027])])
for i in res:look(i);render(str(i)+'-candidate')
s.render.use_border=False;s.render.use_crop_to_border=False;look(73);s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=900;s.render.resolution_y=695;c.data.lens=36*640/1100
render('actual-translated73');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-south-rooted-1765.blend'))
