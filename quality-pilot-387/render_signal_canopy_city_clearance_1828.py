"""Remove older foliage mesh where it occupies solid podium and conspicuous unrooted high fringe.
Candidate tested first; no measured tree-height claim. Other canopy retained.
"""
import bpy,numpy as np,json,time,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-urban-canopy-clearance-1828';O.mkdir(exist_ok=True)
s=bpy.context.scene;c=s.camera;ob=bpy.data.objects['1683 observed mature roadside canopy hull foliage'];bpy.context.view_layer.update()
def w(v):return Vector((v[0],-v[2],v[1]))
# previously exported exact physical podium world-space convex outer perimeter.
poly=np.array([[190.481,613.147],[183.942,644.963],[183.394,644.85],[183.325,644.836],[164.222,620.584],[164.205,620.527],[164.189,620.474],[164.043,619.98],[189.66,612.393]])
# exterior orientation CCW ensures positive cross product inward; signed edge distance.
d=np.roll(poly,-1,axis=0)-poly
if np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1))<0:poly=poly[::-1];d=np.roll(poly,-1,axis=0)-poly
V=np.asarray([tuple(ob.matrix_world@v.co)for v in ob.data.vertices])[:,[0,2,1]]*np.array([1,1,-1]);q=V[:,[0,2]]
inside=np.ones(len(q),bool)
for a,e in zip(poly,d):inside&=(e[0]*(q[:,1]-a[1])-e[1]*(q[:,0]-a[0]))/np.linalg.norm(e)>-.08
inside&=(V[:,1]>-4.1)&(V[:,1]<24.6)
# Candidate near the upper podium edge: suppress only floating foliage in unsupported high strip
# within 7m of north building frontage, not the rooted canopy lower down.
fringe=(V[:,1]>15.2)&(V[:,2]>606.3)&(V[:,2]<618.2)&(V[:,0]>159)&(V[:,0]<190.7)
report={'limits':'Podium convex outer shell is a conservative clearance proxy, not exact solid mesh. Candidate also prunes high old foliage fringe where a visible clipping artifact overlaps facade, inferred not measured. Same eye views and source comparisons required. No other trees/geometry changed.','insideSolidOuterVertices':int(inside.sum()),'highFringeVertices':int(fringe.sum()),'unionVertices':int((inside|fringe).sum()),'oldFaces':len(ob.data.polygons)}
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=28;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
# The same full eye camera was saved in CP904.
eyeLoc=c.location.copy();eyeRot=c.rotation_euler.copy();eyeLens=c.data.lens
cams=json.load(open(J/'signal-tree-fresh-reserves-1822/fresh-camera-public.json'))['views']
def look(q):
 c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H,F=q['W'],q['H'],q['F'];c.data.lens=36*F/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=q['crop'];s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def eye():
 c.location=eyeLoc;c.rotation_euler=eyeRot;c.data.lens=eyeLens;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);return time.time()-t
# Keep original full mesh as hidden evidence/fallback, replace filtered polygons preserving per-face material.
me=ob.data;mask=inside|fringe;keep=[];inds=[]
for p in me.polygons:
 if not any(mask[v]for v in p.vertices):keep.append(tuple(p.vertices));inds.append(p.material_index)
use=np.unique(np.asarray([v for f in keep for v in f],dtype=np.int32));renum=np.full(len(V),-1,np.int32);renum[use]=np.arange(len(use));faces=[tuple(renum[list(f)])for f in keep];verts=[tuple(me.vertices[int(i)].co)for i in use]
m=bpy.data.meshes.new('1828 building-clear mature canopy mesh');m.from_pydata(verts,[],faces);m.update()
for mat in me.materials:m.materials.append(mat)
m.polygons.foreach_set('material_index',np.asarray(inds,np.int32))
q=bpy.data.objects.new('1828 building-clear mature roadside canopy',m);q.matrix_world=ob.matrix_world.copy();s.collection.objects.link(q);ob.hide_render=True;ob.hide_set(True)
report['keptFaces']=len(m.polygons);report['removedFaces']=report['oldFaces']-len(m.polygons);report['actualViews']=[]
for v in cams:look(v);report['actualViews'].append({'label':str(v['row'])+'-candidate','seconds':render(str(v['row'])+'-candidate')})
eye();report['actualViews'].append({'label':'eye-candidate','seconds':render('eye-candidate')})
(O/'clearance-render-public.json').write_text(json.dumps(report,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-building-clear-canopy-1828.blend'))
