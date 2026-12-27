"""Locally reconstruct measured stone parapet and join its deck to the existing raised path.
Only bounded, material-gated rail fragments clipped, preserving other geometry and all navigation.
"""
import bpy,numpy as np,json,time,bmesh
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';D=J/'signal-south-stone-parapet-1767';A=J/'signal-south-parapet-deck-1771';C=J/'signal-south-parapet-views-1769';WIDE=J/'signal-south-roadside-wide-1762';O=J/'signal-south-stone-parapet-render-1771';O.mkdir(exist_ok=True)
join=json.load(open(D/'parapet-join-private.json'));fit=json.load(open(D/'parapet-segment-fit-public.json'));plinth=json.load(open(D/'plinth-step-public.json'));assert all(x['status']=='found'for x in join)
cams={q['row']:q for q in json.load(open(C/'parapet-camera-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(WIDE/'foliage-camera-public.json'))['views'] if q['row']in [69,70]})
s=bpy.context.scene;c=s.camera;res=[70,72];crop=[200,470,1050,800]
rep={'limits':'Local measured stone parapet anchored to one lamp plinth and independently recovered raised deck join. Only locally bounded existing matte iron/cable faces clipped. Temporary end returns and floor underlay inferred. No route navigation change. Training-only fixed floor color for supported pixels; no reserve color.','localReserves':res,'cropXYXY':crop,'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.1;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(i,cropped=True):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=cropped;s.render.use_crop_to_border=cropped
 if cropped:
  x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(lab):
 s.render.filepath=str(O/(lab+'.png'));tt=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-tt});(O/'parapet-render-public.json').write_text(json.dumps(rep,indent=2))
for i in res:
 if not (O/(str(i)+'-baseline.png')).exists():look(i);render(str(i)+'-baseline')
 else:rep['actualViews'].append({'label':str(i)+'-baseline','reusedExactCP885':True})
anchor=np.array(fit['anchorXYZ']);sl=fit['slopeXperZ'];H=fit['heightM'];axis=np.array([sl,1.]);axis/=np.linalg.norm(axis);n=np.array([axis[1],-axis[0]])
wall=np.array([q['wallTopXYZ']for q in join]);old=np.array([q['oldJoinXZ']for q in join]);ywall=np.array([q['wallBaseY']for q in join]);yold=np.array([q['oldDeckY']for q in join]);off=np.array([q['oldEdgeOffsetM']for q in join]);t=(wall[:,[0,2]]-anchor[[0,2]])@axis;tlo,thi=t.min(),t.max()
# Clip only exact rail/cable material faces near measured former boundary. Preserve partial faces beyond endpoints.
ob=bpy.data.objects['1651 retaining edges and inferred non-notch guard'];assert ob.type=='MESH'
if ob.data.users>1:ob.data=ob.data.copy()
bm=bmesh.new();bm.from_mesh(ob.data);bm.faces.ensure_lookup_table();inv=ob.matrix_world.inverted()
matnames={i:m.name for i,m in enumerate(ob.data.materials)}
target=[];outside=[]
def scalar(v):return (np.asarray(v)[[0,2]]-anchor[[0,2]])@axis
def clip(poly,level,keepLow):
 out=[]
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  ta,tb=scalar(a),scalar(b);ia=ta<=level if keepLow else ta>=level;ib=tb<=level if keepLow else tb>=level
  if ia:out.append(a)
  if ia!=ib:out.append(a+(b-a)*((level-ta)/(tb-ta)))
 return np.asarray(out)
for f in list(bm.faces):
 if matnames.get(f.material_index) not in ('1651 inferred six cable rails','1651 inferred matte iron rail'):continue
 p0=np.array([tuple(ob.matrix_world@v.co)for v in f.verts]);p=p0[:,[0,2,1]];p[:,2]*=-1
 tt=(p[:,[0,2]]-anchor[[0,2]])@axis;nn=(p[:,[0,2]]-anchor[[0,2]])@n
 if tt.max()<tlo or tt.min()>thi:continue
 expected=np.interp(np.clip(tt,tlo,thi),t,off)
 if np.max(np.abs(nn-expected))>.95 or p[:,1].min()<-3 or p[:,1].max()>1.:continue
 target.append(f)
 for level,keepLow in [(tlo,True),(thi,False)]:
  q=clip(p,level,keepLow)
  if len(q)>=3:outside.append((q,f.material_index))
assert 10<len(target)<1200,len(target)
before=len(bm.faces);bmesh.ops.delete(bm,geom=target,context='FACES_ONLY')
for poly,mi in outside:
 try:
  vs=[bm.verts.new(inv@w(q))for q in poly];f=bm.faces.new(vs);f.material_index=mi
 except ValueError:pass
bm.to_mesh(ob.data);bm.free();ob.data.update();rep['clippedRailFaces']=len(target);rep['retainedEndFragments']=len(outside);rep['signedOffsetRangeM']=[float(off.min()),float(off.max())]
# Materials: neutral physical granite with fine local stone noise and simple slab joints;
# UV top overlay restricted to corroborated photographed pixels.
def mat(name,rgb,rough=.75):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=next(x for x in m.node_tree.nodes if x.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;return m
def boxmesh(name,V,F,M,mats):
 me=bpy.data.meshes.new(name);me.from_pydata([tuple(w(x))for x in V],[],F);me.update()
 for m in mats:me.materials.append(m)
 for p,i in zip(me.polygons,M):p.material_index=int(i)
 ob=bpy.data.objects.new(name,me);s.collection.objects.link(ob);return ob
stone=mat('1771 pale weathered granite parapet',[.36,.355,.34]);capmat=mat('1771 stone cap',[.48,.47,.44]);jointmat=mat('1771 stone seam',[.20,.205,.20]);ret=mat('1771 inferred concrete backing',[.32,.31,.29])
for m in [stone,capmat,ret]:
 nd=m.node_tree.nodes;lk=m.node_tree.links;b=next(q for q in nd if q.type=='BSDF_PRINCIPLED');g=nd.new('ShaderNodeNewGeometry');tex=nd.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=80;tex.inputs['Detail'].default_value=2;lk.new(g.outputs['Position'],tex.inputs['Vector']);bump=nd.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.22;bump.inputs['Distance'].default_value=.005;lk.new(tex.outputs['Fac'],bump.inputs['Height']);lk.new(bump.outputs['Normal'],b.inputs['Normal'])
def v3(xz,y):return [float(xz[0]),float(y),float(xz[1])]
V=[];F=[];M=[]
def box_rect(x0,x1,normal,y0,y1,depth,mi):
 base=len(V);a=np.array(x0);b=np.array(x1);z0,z1=y0;Z0,Z1=y1
 V.extend([v3(a,z0),v3(b,z1),v3(b-normal*depth,z1),v3(a-normal*depth,z0),v3(a,Z0),v3(b,Z1),v3(b-normal*depth,Z1),v3(a-normal*depth,Z0)])
 for q in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:F.append([base+i for i in q]);M.append(mi)
# Segment stone blocks with mapped height and visible cap. Stone joints physical, not shadows on billboard.
for j in range(len(wall)-1):
 a,b=wall[j],wall[j+1];q0,q1=a[[0,2]],b[[0,2]]
 # 0.45m-depth body, 0.52m cap; narrow visible horizontal underside band.
 box_rect(q0,q1,n,(ywall[j]-.06,ywall[j+1]-.06),(a[1]-.09,b[1]-.09),.44,0)
 box_rect(q0+n*.04,q1+n*.04,n,(a[1]-.10,b[1]-.10),(a[1],b[1]),.52,1)
 box_rect(q0+n*.006,q1+n*.006,n,(ywall[j]+.05,ywall[j+1]+.05),(ywall[j]+.10,ywall[j+1]+.10),.025,2)
 # Supporting retaining wall extends to mapped lower road terrain, not an unrooted suspended slab.
 box_rect(q0-n*.44,q1-n*.44,n,(-5.85,-5.85),(ywall[j],ywall[j+1]),.20,3)
 # Stone panel seam in near face every 2 segments (~1.08m).
 if j%2==0:
  qh=q0+(q1-q0)*.013;box_rect(q0+n*.009,qh+n*.009,n,(ywall[j]+.12,ywall[j]+.12),(a[1]-.12,a[1]-.12),.022,2)
# Actual same plinth visible three corners. Use measured cap width and inferred 0.55m depth to meet wall.
pp=plinth['features'];L=np.array(pp['left_front_cap']['worldXYZ']);R=np.array(pp['right_front_cap']['worldXYZ']);B=np.array(pp['right_front_base']['worldXYZ']);plinthN=np.array([1.,-.88]);plinthN/=np.linalg.norm(plinthN)
box_rect(R[[0,2]],L[[0,2]],plinthN,(B[1],B[1]),(R[1]-.10,L[1]-.10),.57,0)
box_rect(R[[0,2]]+plinthN*.03,L[[0,2]]+plinthN*.03,plinthN,(R[1]-.10,L[1]-.10),(R[1],L[1]),.64,1)
# Short temporary end returns protect against unclosed visual strip edges; explicitly inferred, not actual surveyed rail.
for k in [0,-1]:
 q=wall[k];a0=q[[0,2]];b0=old[k];uu=b0-a0;L0=np.linalg.norm(uu);uu/=L0;side=np.array([uu[1],-uu[0]])
 box_rect(a0,b0,side,(ywall[k]-.05,yold[k]-.05),(q[1],yold[k]+H),.24,0)
boxmesh('1771 source-measured stone parapet and retaining return',V,F,M,[stone,capmat,jointmat,ret])
# continuous wedge between true wall base and existing surveyed deck edge. Slight overlap at the old deck.
# genuine physical slab joints and native UV atlas where training cameras agree.
V=[];F=[];UV=[]
for j in range(len(wall)):
 for q,y in [(wall[j,[0,2]],ywall[j]),(old[j],yold[j]+.004)]:V.append(v3(q,y))
for j in range(len(wall)-1):
 F.append([2*j,2*j+2,2*j+3,2*j+1]);UV.extend([(j/(len(wall)-1),1),((j+1)/(len(wall)-1),1),((j+1)/(len(wall)-1),0),(j/(len(wall)-1),0)])
floor=mat('1771 neutral physical stone slab fallback',[.32,.34,.36],.74);nd=floor.node_tree.nodes;lk=floor.node_tree.links;b=next(q for q in nd if q.type=='BSDF_PRINCIPLED')
g=nd.new('ShaderNodeNewGeometry');tex=nd.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=70;tex.inputs['Detail'].default_value=2;lk.new(g.outputs['Position'],tex.inputs['Vector']);bump=nd.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.17;bump.inputs['Distance'].default_value=.004;lk.new(tex.outputs['Fac'],bump.inputs['Height']);lk.new(bump.outputs['Normal'],b.inputs['Normal'])
# Horizontal slab seam pattern in world coordinates; fixed 1.2m x 0.6m.
def grout(direction,spacing):
 dot=nd.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';dot.inputs[1].default_value=direction;lk.new(g.outputs['Position'],dot.inputs[0]);mod=nd.new('ShaderNodeMath');mod.operation='FLOORED_MODULO';mod.inputs[1].default_value=spacing;lk.new(dot.outputs['Value'],mod.inputs[0]);less=nd.new('ShaderNodeMath');less.operation='LESS_THAN';less.inputs[1].default_value=.009;lk.new(mod.outputs[0],less.inputs[0]);return less
q1=grout([axis[0],-axis[1],0],1.2);q2=grout([n[0],-n[1],0],.6);mixv=nd.new('ShaderNodeMath');mixv.operation='MAXIMUM';lk.new(q1.outputs[0],mixv.inputs[0]);lk.new(q2.outputs[0],mixv.inputs[1]);mix=nd.new('ShaderNodeMixRGB');mix.inputs[1].default_value=(.32,.34,.36,1);mix.inputs[2].default_value=(.16,.17,.18,1);lk.new(mixv.outputs[0],mix.inputs[0]);lk.new(mix.outputs[0],b.inputs['Base Color'])
me=bpy.data.meshes.new('1771 continuous source-supported local deck extension');me.from_pydata([tuple(w(x))for x in V],[],F);me.update();me.materials.append(floor);uv=me.uv_layers.new(name='fixed deck uv');uv.data.foreach_set('uv',np.asarray(UV,np.float32).ravel())
obj=bpy.data.objects.new(me.name,me);s.collection.objects.link(obj)
# Photo atlas mixed with physical fallback in same material, no overlapping plane or z-fighting.
t=nd.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(A/'deck-atlas-private.png'));t.image.pack();t.extension='CLIP';t.interpolation='Linear';em=nd.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1;lk.new(t.outputs['Color'],em.inputs['Color']);mixsh=nd.new('ShaderNodeMixShader');lk.new(t.outputs['Alpha'],mixsh.inputs[0]);lk.new(b.outputs[0],mixsh.inputs[1]);lk.new(em.outputs[0],mixsh.inputs[2]);out=next(x for x in nd if x.type=='OUTPUT_MATERIAL');lk.new(mixsh.outputs[0],out.inputs['Surface']);floor.cycles.emission_sampling='NONE'
rep['supportTexels']=json.load(open(A/'deck-atlas-public.json'))['supportedTexels'];rep['deckQuads']=len(F);rep['wallLengthM']=float(tlo-thi)*-1;rep['physicalJoinHeightDifferenceRangeM']=[float((yold-ywall).min()),float((yold-ywall).max())]
for i in res:look(i);render(str(i)+'-candidate')
look(73,False);s.render.resolution_x=900;s.render.resolution_y=695;render('actual-translated73');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-south-parapet-1771.blend'))
