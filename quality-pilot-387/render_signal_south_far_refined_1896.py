"""Render depth-separated, photo-informed south/east scenic tower masses from the west Bund.
All new geometry is visual context only. Reserve source photographs not used for fitting or textures."""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-south-far-source-1885';T=J/'signal-south-far-gap-towers-1895';O=J/'signal-south-far-refined-1896';O.mkdir(exist_ok=True);s=bpy.context.scene;c=s.camera;bpy.context.view_layer.update()
cams={q['row']:q for q in json.load(open(A/'south-far-cameras-public.json'))['views']};plan=json.load(open(T/'south-far-tower-plan-public.json'))
def w(p):return Vector((p[0],-p[2],p[1]))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=22;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=6000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
crop=[0,130,1050,420];res=[64,74,82];rep={'limits':'New far scenic volumes anchored to source roof features, front polygons inferred from training silhouette and texture corroborated across training photographs. Unseen sides/back and depth estimates not surveyed; no navigable east side. Actual reserves.','cropXYXY':crop,'reserves':res,'views':[],'towers':[]}
def look(i):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(name):
 s.render.filepath=str(O/(name+'.png'));now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'label':name,'seconds':time.time()-now});(O/'south-far-render-public.json').write_text(json.dumps(rep,indent=2))
# Existing baselines are identical CP918 geometry for the skyline crop.
import shutil
for i in res:shutil.copy2(J/'signal-south-far-render-1893'/f'{i}-baseline.png',O/f'{i}-baseline.png')
# Reject new duplicate right tower (baseline was better in all independent tests).
right=bpy.data.objects.get('1893 right-tower depth scenic mass');assert right;bpy.data.objects.remove(right,do_unlink=True)
# Merge the independently validated near tree correction from the separate branch with existing geometry.
src=J/'signal-forward-canopy-near-refined-1892/signal-dusk-near-canopy-refined-1892.blend'
nr=json.load(open(J/'signal-forward-canopy-near-refined-1892/canopy-refinement-public.json'));m={name:(r['prototype'],'branches' if 'branches' in name else 'leaves')for r in nr['placements']for name in r['objects']}
with bpy.data.libraries.load(str(src),link=False)as(f,b):b.objects=list(m)
near=bpy.data.collections.new('1896 selected near tree gap');s.collection.children.link(near)
for o in b.objects:
 typ,kind=m[o.name];data=bpy.data.objects[f'1820 connected tree {typ} branches' if kind=='branches' else f'1820 irregular tree {typ} lobed leaf sprays'].data;dup=o.data;assert len(dup.polygons)==len(data.polygons);o.data=data;near.objects.link(o);o.hide_render=False;o.hide_set(False)
 if dup.users==0:bpy.data.meshes.remove(dup)
rep['removedNewRightTower']=True;rep['mergedNearTrees']=len(m)//2
col=bpy.data.collections['1893 depth-separated south far scenic buildings']
def mat(name,color,rough=.78):
 m=bpy.data.materials.new('1893 '+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Roughness'].default_value=rough;return m,b
for r in plan['records']:
 name=r['name'];P=np.array(r['frontCenterXZ']);t=np.array(r['alongXZ']);n=np.array(r['facingXZ']);poly=np.array(r['frontPolygonUY']);depth=r['depthM'];u0,u1,y0,y1=r['uvBounds'];base=np.clip(np.asarray(r['sourceMedianRGB'])*1.06,0,1)**2.2
 front,bs=mat(name+' physical observed front',base);side,_=mat(name+' inferred rear and sides',base*.84);roof,_=mat(name+' inferred upper cap',np.minimum(base*1.08,1))
 nodes=front.node_tree.nodes;links=front.node_tree.links;img=nodes.new('ShaderNodeTexImage');img.image=bpy.data.images.load(str(T/f'{name}-front-private.png'));img.image.pack();img.extension='CLIP';u=nodes.new('ShaderNodeUVMap');u.uv_map='fixedFront';links.new(u.outputs['UV'],img.inputs['Vector']);mix=nodes.new('ShaderNodeMixRGB');mix.inputs[1].default_value=(*base,1);links.new(img.outputs['Alpha'],mix.inputs[0]);links.new(img.outputs['Color'],mix.inputs[2]);links.new(mix.outputs[0],bs.inputs['Base Color'])
 # Closed prism from front source silhouette, backside shifted away from promenade, bottom below mapped land datum.
 F0=np.array([[P[0]+t[0]*uu,yy,P[1]+t[1]*uu]for uu,yy in poly]);F0[-2:,1]=-5.7
 back=F0.copy();back[:,[0,2]]-=n*depth;V=np.vstack([F0,back]);N=len(F0)
 def orient(q,out):
  q=list(q);a=V[q]
  if np.cross(a[1]-a[0],a[2]-a[0])@out<0:q=q[::-1]
  return q
 faces=[orient(range(N),np.array([n[0],0,n[1]])),orient(range(N,2*N),np.array([-n[0],0,-n[1]]))];mi=[0,1]
 for k in range(N):
  j=(k+1)%N;q=[k,j,j+N,k+N];a0=V[q];out=a0.mean(0)-V.mean(0);faces.append(orient(q,out));mi.append(2 if a0.mean(0)[1]>.70*y1 else 1)
 me=bpy.data.meshes.new(f'1893 {name} depth scenic mass');me.from_pydata([tuple(w(v))for v in V],[],faces);me.update()
 for m in [front,side,roof]:me.materials.append(m)
 for p0,k in zip(me.polygons,mi):p0.material_index=k
 uv=me.uv_layers.new(name='fixedFront')
 for lp in me.loops:
  v=V[lp.vertex_index];uu=(v[[0,2]]-P)@t;uv.data[lp.index].uv=(float((uu-u0)/(u1-u0)),float((v[1]-y0)/(y1-y0)))
 ob=bpy.data.objects.new(me.name,me);col.objects.link(ob);rep['towers'].append({'name':name,'faces':len(faces),'frontWidthM':r['widthM'],'heightM':r['heightM'],'depthM':depth,'sourceSupportedTexels':r['supportedTexels']})
bpy.context.view_layer.update()
for i in res:look(i);render(f'{i}-candidate')
# Translated normal walking height from local deck, heading slightly east-south.
deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];xz=np.array([240.,582.3]);iv=deck.matrix_world.inverted();ok,k,no,ix=deck.ray_cast(iv@w([xz[0],9,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok;gy=float((deck.matrix_world@k).z);C=np.array([xz[0],gy+1.65,xz[1]]);target=C+np.array([.82*25,.45,.57*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050;s.cycles.samples=32;render('eye-south-east')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-south-far-refined-1896.blend'))
