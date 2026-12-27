"""Physical roof crown from multi-camera silhouette rings and independently measured spire.
Remove all residual generic crown/underside geometry, preserve corrected shaft and podium.
"""
import bpy,bmesh,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';D=J/'signal-south-guangming-1768';A=J/'signal-guangming-crown-profile-1793';O=J/'signal-guangming-measured-crown-1794';O.mkdir(exist_ok=True);fit=json.load(open(A/'crown-profile-public.json'));rings=np.array(fit['ringsXYZ']);y=rings[:,0,1];res=[62,69,70];crop=[390,100,710,755];cams={q['row']:q for q in json.load(open(D/'guangming-context-public.json'))['views']};s=bpy.context.scene;c=s.camera
rep={'limits':'Multi-tier crown from 12 training silhouette constraints and measured spire. Exact decorative relief remains approximate. Old generic crown is removed rather than retaining floating plane artifacts. Three wholly held-out source crops plus translated view. Physical materials with separate fixed photographic shaft layer.','localReserves':res,'cropXYXY':crop,'actualViews':[]}
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=28;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(i,cropped=True):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=cropped;s.render.use_crop_to_border=cropped
 if cropped:
  x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(lab):
 s.render.filepath=str(O/(lab+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-t});(O/'measured-crown-render-public.json').write_text(json.dumps(rep,indent=2))
# Source 1791 already has connected podium support. Remove all >100.2 m from original object and only crown portion of 1791 transition.
for name in ['1651 Bright source-consistent physical crown','1791 connected crown and podium cap']:
 ob=bpy.data.objects[name];bm=bmesh.new();bm.from_mesh(ob.data)
 kill=[f for f in bm.faces if min((ob.matrix_world@v.co).z for v in f.verts)>=100.19]
 assert len(kill)>5,(name,len(kill));rep[name+'RemovedFaces']=len(kill);bmesh.ops.delete(bm,geom=kill,context='FACES_ONLY');bm.to_mesh(ob.data);bm.free();ob.data.update()
# Material base values inspired by actual gray-blue metal/glass appearance; no source photo emission.
def mat(name,rgb,rough,metal=0):
 m=bpy.data.materials.new('1794 '+name);m.use_nodes=True;b=next(q for q in m.node_tree.nodes if q.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
mats=[bpy.data.materials['1788 pale limestone shaft'],mat('muted blue-green crown glass',[.105,.175,.23],.32,.18),mat('dark painted window mullion',[.045,.065,.08],.48,.30),mat('weathered green-gray metallic roof',[.16,.205,.195],.52,.45),mat('pale metal cornice trim',[.35,.38,.35],.45,.40),mat('spire weathered metal',[.29,.31,.29],.46,.55)]
V=[];F=[];MI=[]
def quad(q,m):
 i=len(V);V.extend([list(x)for x in q]);F.append([i,i+1,i+2,i+3]);MI.append(m)
def ring_face(p,q,mi):
 for k in range(len(p)):
  j=(k+1)%len(p);a=np.array([p[k],p[j],q[j],q[k]]);ce=np.r_[((p[:,0]+q[:,0]).mean()/2),a[:,1].mean(),((p[:,2]+q[:,2]).mean()/2)]
  if np.cross(a[1]-a[0],a[2]-a[0])@(a.mean(0)-ce)<0:a=a[::-1]
  quad(a,mi)
def expand(p,sc=1.02,up=0):
 q=p.copy();cen=q[:,[0,2]].mean(0);q[:,[0,2]]=cen+(q[:,[0,2]]-cen)*sc;q[:,1]+=up;return q
# Each ring follows the measured silhouette; close the outer metal shell with small physical ledges at upper tiers.
p=rings[1];ring_face(expand(p,1.004,-.17),expand(p,1.004,.15),4)
for k in range(1,len(rings)-1):
 p,q=rings[k],rings[k+1];mi=1 if k<=2 else 3
 ring_face(p,q,mi)
 if k>=3:
  ring_face(expand(p,1.014,-.08),expand(p,1.014,.08),4)
 # actual crown lower region has repeated framed glass panes; upper step bands physical.
 if k<=2:
  for j in range(len(p)):
   l=(j+1)%len(p);e=p[l]-p[j];L=np.linalg.norm(e[[0,2]]);count=max(2,round(L/1.35));n=np.array([e[2],0.,-e[0]])/L;cent=p.mean(0);mid=(p[j]+p[l])/2
   if n@(mid-cent)<0:n=-n
   for m in range(count+1):
    u=m/count;b=p[j]*(1-u)+p[l]*u+n*.045;t=q[j]*(1-u)+q[l]*u+n*.045;d=e/L*.04;quad([b-d,b+d,t+d,t-d],2)
   # two horizontal glass bands inside each loft
   for u in [.33,.66]:
    a=p[j]*(1-u)+q[j]*u+n*.04;b=p[l]*(1-u)+q[l]*u+n*.04;quad([a,b,b+[0,.085,0],a+[0,.085,0]],2)
# Spire is visual architectural element from measured endpoints only.
tip=np.array(fit['spireTipXYZ']);base=rings[-1].mean(0)
for k in range(24):
 a,b=2*np.pi*k/24,2*np.pi*(k+1)/24;v0=np.array([np.cos(a),0,np.sin(a)]);v1=np.array([np.cos(b),0,np.sin(b)])
 quad([base+v0*.23,base+v1*.23,tip+v1*.035,tip+v0*.035],5)
me=bpy.data.meshes.new('1794 measured six-sided crown and architectural spire');me.from_pydata([tuple(w(x))for x in V],[],F);me.update()
for m in mats:me.materials.append(m)
for p,i in zip(me.polygons,MI):p.material_index=i
ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob);rep['crownFaces']=len(F)
atl=[o for o in bpy.data.objects if o.name.startswith('1788 fixed corroborated shaft appearance')]
# render physical and observed appearance options.
for o in atl:o.hide_render=True
for i in res:look(i);render(str(i)+'-physical')
for o in atl:o.hide_render=False
# Fixed corroborated crown appearance, separate from physical mesh materials.
T=J/'signal-guangming-crown-atlas-1795';data=json.load(open(T/'crown-atlas-public.json'))
for item in data['faces']:
 z=np.array(item['quadXYZ'])+np.array(item['outwardNormalXYZ'])*.035
 me=bpy.data.meshes.new('1795 fixed photo crown '+str(item['tier'])+'-'+str(item['edge']));me.from_pydata([tuple(w(x))for x in z],[],[(0,1,2,3)]);me.update();uv=me.uv_layers.new(name='fixed crown surface UV');uv.data.foreach_set('uv',np.array([(0,0),(1,0),(1,1),(0,1)],np.float32).ravel())
 m=bpy.data.materials.new(me.name);m.use_nodes=True;nd=m.node_tree.nodes;nd.clear();lk=m.node_tree.links;tex=nd.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(T/item['texturePrivateFile']));tex.image.pack();tex.interpolation='Linear';tex.extension='CLIP';tr=nd.new('ShaderNodeBsdfTransparent');pr=nd.new('ShaderNodeBsdfPrincipled');pr.inputs['Roughness'].default_value=.52;lk.new(tex.outputs['Color'],pr.inputs['Base Color']);lk.new(tex.outputs['Color'],pr.inputs['Emission Color']);pr.inputs['Emission Strength'].default_value=.18;mx=nd.new('ShaderNodeMixShader');lk.new(tex.outputs['Alpha'],mx.inputs[0]);lk.new(tr.outputs[0],mx.inputs[1]);lk.new(pr.outputs[0],mx.inputs[2]);out=nd.new('ShaderNodeOutputMaterial');lk.new(mx.outputs[0],out.inputs['Surface']);m.cycles.emission_sampling='NONE';me.materials.append(m);ob=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob);ob.visible_shadow=False;ob.visible_diffuse=False;ob.visible_glossy=False
rep['crownAtlasSupportedTexels']=sum(q['supportedTexels']for q in data['faces'])
for i in res:look(i);render(str(i)+'-atlas')
look(73,False);s.render.resolution_x=900;s.render.resolution_y=818;render('actual-translated73');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-measured-crown-1794.blend'))
