"""Replace the two bounded but overly uniform tree crowns with connected inferred botanical geometry.
No heldout imagery is used for geometry or surface fitting.
"""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-tree-branch-clusters-1830';O=J/'signal-tree-branch-render-1832';O.mkdir(exist_ok=True)
s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];cams={q['row']:q for q in json.load(open(J/'signal-south-roadside-wide-1762/foliage-camera-public.json'))['views']};crop=[350,180,680,610];rep={'limits':'Source-bounded canopy; modeled branch topology, lobed leaf appearance, bark and individual leaf orientation are inferred. No reserve used in fitting. Only two prior tree crowns and branches are replaced; ground, navigation and architecture unchanged.','actualViews':[],'trees':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def W(v):return np.asarray(v)[...,[0,2,1]]*np.array([1,-1,1])
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(i):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();width,height=q['W'],q['H'];c.data.lens=36*q['F']/width;s.render.resolution_x=width;s.render.resolution_y=height;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/width;s.render.border_max_x=x1/width;s.render.border_min_y=(height-y1)/height;s.render.border_max_y=(height-y0)/height
def eye(xz,heading,up=.8):
 inv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok
 p=np.array([xz[0],float((deck.matrix_world@p).z)+1.65,xz[1]]);q=p+np.array([heading[0]*25,up,heading[1]*25]);c.location=w(p);c.rotation_euler=(w(q)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050
 return p.tolist()
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':name,'seconds':time.time()-t});(O/'tree-render-public.json').write_text(json.dumps(rep,indent=2))
for i in [69,70]:
 import shutil
 shutil.copy2(J/'signal-tree-branch-render-1820'/f'{i}-candidate.png',O/f'{i}-baseline.png')
# Selected CP901 eye exact baseline already exists. No duplicate render.
rep['eyeCameraXYZ']=eye([242.58,581.85],[-1,.32])
rep['eyeBaseline']='Reuse exact CP901 eye-candidate.png'
def mat(name,color):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);return m,b
# Pale, irregular, subtly exfoliating bark: elongated patches in metric world space.
bark,b=mat('1832 pale mottled mature tree bark',(.28,.24,.17));n=bark.node_tree.nodes;l=bark.node_tree.links;b.inputs['Roughness'].default_value=.88;b.inputs['Specular IOR Level'].default_value=.18
g=n.new('ShaderNodeNewGeometry');m=n.new('ShaderNodeVectorMath');m.operation='MULTIPLY';m.inputs[1].default_value=(5.8,5.8,2.5);l.new(g.outputs['Position'],m.inputs[0]);noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=1.9;noise.inputs['Detail'].default_value=3.3;noise.inputs['Roughness'].default_value=.72;l.new(m.outputs[0],noise.inputs['Vector']);r=n.new('ShaderNodeValToRGB');cr=r.color_ramp;cr.elements[0].position=.22;cr.elements[0].color=(.075,.067,.047,1);cr.elements[1].position=.78;cr.elements[1].color=(.48,.43,.32,1)
for pos,col in [(.39,(.17,.14,.10,1)),(.51,(.36,.32,.24,1)),(.63,(.24,.28,.17,1))]:cr.elements.new(pos).color=col
l.new(noise.outputs['Fac'],r.inputs[0]);l.new(r.outputs[0],b.inputs['Base Color']);f=n.new('ShaderNodeTexNoise');f.inputs['Scale'].default_value=60;f.inputs['Detail'].default_value=3;l.new(m.outputs[0],f.inputs['Vector']);bum=n.new('ShaderNodeBump');bum.inputs['Strength'].default_value=.27;bum.inputs['Distance'].default_value=.008;l.new(f.outputs['Fac'],bum.inputs['Height']);l.new(bum.outputs[0],b.inputs['Normal'])
# Separate leaf color shades scatter light through thin leaf surfaces, not photographic emission.
leafm=[]
for i in range(10):
 t=i/9;color=(.025+.024*t,.065+.060*t,.007+.012*t)
 mm,bb=mat(f'1832 broad foliage pigment {i:02d}', color);nodes=mm.node_tree.nodes;links=mm.node_tree.links;bb.inputs['Roughness'].default_value=.53+.16*(1-t);bb.inputs['Specular IOR Level'].default_value=.26
 output=nodes.get('Material Output');trans=nodes.new('ShaderNodeBsdfTranslucent');trans.inputs[0].default_value=(color[0]*1.6,color[1]*1.55,color[2]*1.2,1);mix=nodes.new('ShaderNodeMixShader');mix.inputs[0].default_value=.23;links.new(bb.outputs[0],mix.inputs[1]);links.new(trans.outputs[0],mix.inputs[2]);links.new(mix.outputs[0],output.inputs[0])
 ng=nodes.new('ShaderNodeTexNoise');ng.inputs['Scale'].default_value=110;ng.inputs['Detail'].default_value=2;geo=nodes.new('ShaderNodeNewGeometry');links.new(geo.outputs['Position'],ng.inputs['Vector']);bm=nodes.new('ShaderNodeBump');bm.inputs['Strength'].default_value=.10;bm.inputs['Distance'].default_value=.001;links.new(ng.outputs['Fac'],bm.inputs['Height']);links.new(bm.outputs[0],bb.inputs['Normal']);leafm.append(mm)
def mesh(name,vertices,faces,mats,indices=None,smooth=False):
 me=bpy.data.meshes.new(name);me.from_pydata(vertices.tolist() if isinstance(vertices,np.ndarray)else vertices,[],faces.tolist() if isinstance(faces,np.ndarray)else faces);me.update();ob=bpy.data.objects.new(name,me);s.collection.objects.link(ob)
 for m in mats:me.materials.append(m)
 if indices is not None:me.polygons.foreach_set('material_index',np.asarray(indices,np.int32))
 if smooth:me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool))
 return ob
def norm(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
def basis(d):
 k=np.zeros_like(d);k[...,1]=1;bad=np.abs(d[...,1])>.94;k[bad]=[1,0,0];a=norm(np.cross(d,k));return a,np.cross(d,a)
for name,seed in [('B',333),('A',921)]:
 for suf in ['branching','supported leaves']:
  ob=bpy.data.objects[f'1763 south rooted tree {name} {suf}'];ob.hide_render=True;ob.hide_set(True)
 data=np.load(A/f'tree-{name}-topology-private.npz');P,par,rad=data['nodes'],data['parent'],data['radii'];q,weights,ci=data['clusters'],data['weights'],data['clusterNode'];rng=np.random.default_rng(seed)
 # Each branch is a tapered connected frustum with junction overlap.
 v=[];f=[];branch_idx=[]
 twig,b2=mat('1832 fine dark olive brown twigs',(.061,.045,.023));b2.inputs['Roughness'].default_value=.83
 # Crown twigs were visibly too thick and pale. Preserve trunks, taper fine branching.
 rad=rad.copy();rad[rad<.055]*=.48
 for j in range(1,len(P)):
  i=par[j];d=norm(P[j]-P[i]);a,b0=basis(d[None,:]);a=a[0];b0=b0[0];k=10 if rad[i]>.07 else 6
  t=np.arange(k)*2*np.pi/k;ring=np.cos(t)[:,None]*a+np.sin(t)[:,None]*b0;start=P[i]-d*min(.05,rad[i]);end=P[j]+d*min(.025,rad[j])
  off=len(v);v.extend(W(start+ring*rad[i]).tolist());v.extend(W(end+ring*rad[j]).tolist())
  f.extend([(off+u,off+(u+1)%k,off+k+(u+1)%k,off+k+u) for u in range(k)]);branch_idx.extend([int(rad[j]<.032)]*k)
 mesh(f'1832 connected tree {name} branches',v,f,[bark,twig],branch_idx,smooth=True)
 # Irregular branch-linked sprays with variable density and leaf shape. Use 5 sprays per cluster,
 # then attach each leaf to one spray; avoid filling the whole fine voxel hull uniformly.
 count=np.clip((weights*76).astype(int),30,99);cent=np.repeat(q,count,axis=0);ind=np.repeat(np.arange(len(q)),count);N=len(cent)
 main=norm(P[ci]-P[par[ci]]);a,b0=basis(main)
 # Each spray extends 20–50 cm around the twig endpoint, with occasional gaps.
 phase=rng.uniform(0,2*np.pi,(len(q),5));spray_dir=norm(main[:,None,:]*rng.uniform(.1,.7,(len(q),5,1))+a[:,None,:]*np.cos(phase)[...,None]+b0[:,None,:]*np.sin(phase)[...,None])
 sp=rng.integers(0,5,N);sd=spray_dir[ind,sp];sa,sb=basis(sd);t=rng.uniform(.04,.54,N);cent+=sd*t[:,None]+sa*rng.normal(0,.118,(N,1))+sb*rng.normal(0,.118,(N,1))
 # Leaf long axes angled away from spray, normals tilted and mixed (wind-free).
 ang=rng.uniform(0,2*np.pi,N);axis=norm(.35*sd+sa*np.cos(ang)[:,None]+sb*np.sin(ang)[:,None]+np.array([0,-.18,0]));u,v0=basis(axis);roll=rng.normal(.1,.65,N);side=norm(u*np.cos(roll)[:,None]+v0*np.sin(roll)[:,None]);normal=norm(np.cross(axis,side))
 length=rng.uniform(.127,.222,N);width=length*rng.uniform(.73,1.02,N)
 # Rounded lobed outline: one central rib rises above the coarsely folded surface.
 outline=np.array([[0,-.45],[-.41,-.29],[-.32,-.07],[-.52,.12],[-.23,.22],[-.21,.38],[0,.57],[.23,.38],[.24,.21],[.52,.10],[.31,-.09],[.41,-.3]])
 pos=cent[:,None,:]+side[:,None,:]*outline[None,:,0,None]*width[:,None,None]+axis[:,None,:]*outline[None,:,1,None]*length[:,None,None];mid=cent+normal*(length*.055)[:,None];verts=W(np.concatenate([pos,mid[:,None,:]],axis=1)).reshape(-1,3)
 f0=np.array([[12,k,(k+1)%12] for k in range(12)],np.int32);faces=(np.arange(N,dtype=np.int32)[:,None,None]*13+f0[None,:,:]).reshape(-1,3)
 palette=data['palette'];green=palette[:,1];shade=np.clip(np.round((green[ind]-np.percentile(green,10))/max(.015,np.percentile(green,95)-np.percentile(green,10))*7+rng.normal(1,1.25,N)),0,9).astype(np.int32)
 mesh(f'1832 irregular tree {name} lobed leaf sprays',verts,faces,leafm,np.repeat(shade,12))
 rep['trees'].append({'name':name,'branchNodes':len(P),'connectedClusters':len(q),'modeledLeaves':N,'leafTriangles':len(faces),'hiddenPriorObjects':2})
for i in [69,70]:look(i);render(f'{i}-candidate')
eye([242.58,581.85],[-1,.32]);s.cycles.samples=32;s.cycles.adaptive_threshold=.10;render('eye-candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-instance-branch-clusters-1832.blend'))

