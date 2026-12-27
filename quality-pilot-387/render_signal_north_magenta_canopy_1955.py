"""Reference-constrained small magenta textile shade on real modeled deck.
Five training images fit apex/eaves; generic pole/weighted base and small inferred
counter only. Keep walk corridor clear, relocate one synthetic actor if intersecting pole."""
import bpy,json,numpy as np,math,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-vendor-fixtures-1954';A=J/'signal-reintegrated-context-1941';G=json.load(open(O/'magenta-canopy-visual-fit-public.json'));M=json.load(open(O/'magenta-canopy-training-color-public.json'));Q=json.load(open(A/'north-context-reserve57-public.json'));D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'][:,[0,2]];s=bpy.context.scene;c=s.camera
C=np.asarray(G['centerXZ']);H=G['heightM'];drop=G['dropM'];radius=G['radiusM'];yaw=G['yawRad'];ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];iv=ob.matrix_world.inverted();t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618])
assert np.min(np.linalg.norm(D-C,axis=1))>2.6
def w(xz,y):return Vector((xz[0],-xz[1],y))
def support(xz):
 P=w(xz,12);ok,k,no,idx=ob.ray_cast(iv@P,iv.to_3x3()@Vector((0,0,-1)),distance=30);return float((ob.matrix_world@k).z)if ok else None
ground=support(C);assert ground is not None and abs(ground-G['groundYApprox'])<.45
# Validate footprint and canopy perimeter over actual upper path (the eaves may extend
# beyond the weight by 1.6m, but must not intrude into the narrow measured walk spine).
perimeter=[]
for angle in np.arange(8)*np.pi/4+yaw:
 z=C+radius*np.array([np.cos(angle),np.sin(angle)]);p=support(z);perimeter.append(p)
assert sum(p is not None for p in perimeter)>=7,perimeter
assert H-drop>1.9
# Resolve close collision with synthetic actors, not with real tracked pedestrians.
actors=[o for o in s.objects if o.type=='EMPTY' and o.instance_type=='COLLECTION' and 'visitor' in o.name.lower() and not o.hide_render]
moved=[]
for o in actors:
 pos=np.array([o.location.x,-o.location.y]);dist=float(np.linalg.norm(pos-C))
 if dist>.60:continue
 old=pos.copy();oldY=support(old);oldloc=list(o.location);ok=False
 for off in [1.25,-1.25,1.65,-1.65]:
  p=old+t*off;g=support(p)
  if g is None or min(np.linalg.norm(p-C),np.min(np.linalg.norm(D-p,axis=1)))<1.1:continue
  others=[np.linalg.norm(p-np.array([q.location.x,-q.location.y])) for q in actors if q!=o]
  if others and min(others)<.85:continue
  o.location.x=p[0];o.location.y=-p[1];o.location.z+=g-oldY;ok=True;moved.append({'name':o.name,'oldLocation':oldloc,'newLocation':list(o.location),'poleClearanceM':float(np.linalg.norm(p-C))});break
 assert ok,('could not move synthetic actor clear of pole',o.name)
bpy.context.view_layer.update()
coll=bpy.data.collections.new('1955 magenta shade visual fixture');s.collection.children.link(coll)
def mat(name,col,rough=.65,metal=0,emit=0):
 m=bpy.data.materials.new('1955 canopy '+name);m.use_nodes=True;b=m.node_tree.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if emit:b.inputs['Emission Color'].default_value=(*col,1);b.inputs['Emission Strength'].default_value=emit
 return m
col=np.array(M['estimatedLinearBaseColor']);cloth=mat('source magenta textile',tuple(col),.83,0,.06);b=cloth.node_tree.nodes['Principled BSDF'];b.inputs['Sheen Weight'].default_value=.22
under=mat('magenta valance hem',tuple(col*.65),.89,0,.02);metal=mat('muted anodized ribs',(.23,.235,.24),.45,.65);base=mat('dark stand weight',(.055,.063,.067),.71,.10)
names=[]
def objmesh(name,V,F,mat):
 me=bpy.data.meshes.new('1955 '+name);me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('1955 magenta shade '+name,me);coll.objects.link(o);me.materials.append(mat);names.append(o.name);return o
# 8-panel gently sagging canopy, physically fixed and thickness not a billboard.
angles=np.arange(32)*2*np.pi/32+yaw;V=[w(C,ground+H)];rings=[.25,.5,.75,1.]
for rr in rings:
 for k,a in enumerate(angles):
  # straight eaves between octagonal spoke corners; modest sag across textile panels.
  phase=((a-yaw)%(np.pi/4))-np.pi/8;rad=radius*rr*np.cos(np.pi/8)/np.cos(phase)
  y=ground+H-drop*(rr**.87)-.018*np.sin(np.pi*rr)**2*(1-np.cos(8*(a-yaw)))/2
  V.append(w(C+rad*np.array([np.cos(a),np.sin(a)]),y))
F=[(0,1+(k+1)%32,1+k) for k in range(32)]
for ring in range(len(rings)-1):
 a=1+ring*32;b=a+32
 F.extend([(a+k,a+(k+1)%32,b+(k+1)%32,b+k) for k in range(32)])
o=objmesh('eight curved textile panels',V,F,cloth);mod=o.modifiers.new('visible thin textile thickness','SOLIDIFY');mod.thickness=.006
# Short dark magenta fascia/valance and visible seams at the support ribs.
outer=V[-32:];vv=list(outer)+[x-Vector((0,0,.105)) for x in outer];faces=[(k,(k+1)%32,(k+1)%32+32,k+32)for k in range(32)];objmesh('fabric valance',vv,faces,under)
def rod(name,p0,p1,rad,m):
 A=Vector(p0);B=Vector(p1);D=B-A
 bpy.ops.mesh.primitive_cylinder_add(vertices=12,radius=rad,depth=D.length,location=(A+B)/2);o=bpy.context.object;o.name='1955 magenta shade '+name;o.rotation_euler=D.to_track_quat('Z','Y').to_euler()
 for c in list(o.users_collection):c.objects.unlink(o)
 coll.objects.link(o);o.data.materials.append(m);names.append(o.name);return o
rod('center support pole',w(C,ground+.07),w(C,ground+H),.030,metal)
rod('weighted base low',w(C,ground+.01),w(C,ground+.105),.26,base)
for j,a in enumerate(np.arange(8)*np.pi/4+yaw):
 e=C+radius*np.array([np.cos(a),np.sin(a)]);rod(f'rib {j}',w(C,ground+H-.035),w(e,ground+H-drop-.035),.012,metal)
 rod(f'lower rib support {j}',w(C,ground+H-drop-.26),w(C+.55*(e-C),ground+H-drop*.57-.07),.010,metal)
# Scene is real fixture + shade; don't invent separate vendor graphics/counter when actual
# lower trolley is ambiguous in training fit. A small stand weight is inferred.
rep={'limits':'Five training views constrain fixed shade shape and color. Real deck ray support, synthetic visitor pole collision resolved. Pole, ribs and stand inferred for physical visual consistency; adjacent cart left unmodeled rather than conflate uncertain lower anchor. No source identity or reserve fit.','groundY':ground,'perimeterDeckYs':perimeter,'minCameraCenterM':float(np.min(np.linalg.norm(D-C,axis=1))),'heightM':H,'eaveHeightM':H-drop,'radiusM':radius,'movedAnonymousActors':moved,'objects':names,'views':[]}
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
def render(name):
 s.render.filepath=str(O/(name+'.png'));t0=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'seconds':time.time()-t0});(O/'magenta-canopy-render-public.json').write_text(json.dumps(rep,indent=2))
def W(p):return Vector((p[0],-p[2],p[1]))
c.location=W(Q['C']);c.rotation_euler=(W(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=Q['W'];s.render.resolution_y=Q['H'];c.data.lens=36*Q['F']/Q['W'];render('source57-blue-cart-canopy')
# Actual walking height offset landward of source canopy.
eyeXZ=C+t*7+n*4.0;gy=support(eyeXZ);assert gy is not None
eye=np.array([eyeXZ[0],gy+1.65,eyeXZ[1]]);aim=np.array([C[0],ground+1.35,C[1]]);c.location=W(eye);c.rotation_euler=(W(aim)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=900;s.render.resolution_y=562;c.data.lens=36*620/1050;render('eye-magenta-canopy')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-north-fixtures-1955.blend'))
