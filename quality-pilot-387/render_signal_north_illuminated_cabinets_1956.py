"""Two small source-located illuminated vendor cabinets near confirmed textile shade.
Actual deck support/clearance and independent visual comparison. Generic unbranded
visual props; light/color approximate, no moving/operational replica."""
import bpy,bmesh,json,numpy as np,time,math
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-vendor-fixtures-1954';A=J/'signal-reintegrated-context-1941';G=json.load(open(O/'yellow-cabinet-fit-public.json'));M=json.load(open(O/'yellow-cabinet-training-color-public.json'));Q=json.load(open(A/'north-context-reserve57-public.json'));D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'][:,[0,2]];s=bpy.context.scene;c=s.camera
ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];iv=ob.matrix_world.inverted();t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618]);bpy.context.view_layer.update()
def w(P,z):return Vector((P[0],-P[1],z))
def support(P):
 x=w(P,12);ok,k,nn,idx=ob.ray_cast(iv@x,iv.to_3x3()@Vector((0,0,-1)),distance=30)
 if not ok:return None
 g=float((ob.matrix_world@k).z);hit,loc,normal,idx,top,_=s.ray_cast(bpy.context.evaluated_depsgraph_get(),x,Vector((0,0,-1)),distance=30)
 return g if hit and (top.original==ob.original or abs(loc.z-g)<.04)else None
coll=bpy.data.collections.new('1956 source-bounded lit vendor cabinets');s.collection.children.link(coll)
def mat(name,col,rough=.55,metal=0,emit=0):
 m=bpy.data.materials.new('1956 cabinet '+name);m.use_nodes=True;b=m.node_tree.nodes['Principled BSDF'];b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if emit:b.inputs['Emission Color'].default_value=(*col,1);b.inputs['Emission Strength'].default_value=emit
 return m
metal=mat('aluminum edge',(.38,.42,.43),.31,.60);body=mat('pale grey painted lower panels',(.26,.32,.33),.50,.10);base=mat('rubber dark wheel',(.014,.016,.019),.83);brown=mat('brown lower cabinet',(.15,.085,.055),.54,.05);teal=mat('pale blue counter top',(.21,.37,.41),.44,.15);side=mat('frosted glass side',(.30,.35,.32),.31,.08)
names=[];rc=[]
def mesh(name,v,faces,material,bevel=.008):
 me=bpy.data.meshes.new('1956 '+name);me.from_pydata(v,[],faces);me.update();bm=bmesh.new();bm.from_mesh(me);bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces));bm.to_mesh(me);bm.free();me.update()
 o=bpy.data.objects.new('1956 lit vendor cabinet '+name,me);coll.objects.link(o);me.materials.append(material)
 if bevel:q=o.modifiers.new('soft visible edge','BEVEL');q.width=bevel;q.segments=2
 names.append(o.name);return o
def box(C,q,d,y,l,wd,h,material,name,bevel=.008):
 V=[w(C+(q+a*l/2)*t+(d+b*wd/2)*n,y+k*h/2)for k in [-1,1]for a,b in [(-1,-1),(1,-1),(1,1),(-1,1)]];F=[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)];return mesh(name,V,F,material,bevel)
actors=[o for o in s.objects if o.type=='EMPTY' and o.instance_type=='COLLECTION' and 'visitor' in o.name.lower() and not o.hide_render];moved=[];placements=[]
for key,width,length in [('tallYellow',.67,.72),('nearYellow',.74,.70)]:
 q=G['fits'][key];assert q['cvMedianPx']<7;C=np.array(q['centerXZ']);h=q['heightM'];# Visual footprint; source fit is primarily vertical midline.
 # Move synthetic visitor root only if it intersects new fixture, never source people.
 for o in actors:
  P=np.array([o.location.x,-o.location.y]);d=P-C;clear=np.hypot(max(abs(d@t)-length/2,0),max(abs(d@n)-width/2,0))
  if clear>.48:continue
  old=list(o.location);g0=float((ob.matrix_world@ob.ray_cast(iv@w(P,12),iv.to_3x3()@Vector((0,0,-1)),distance=30)[1]).z)
  ok=False
  for delta in [t*.95,-t*.95,n*.85,-n*.85,t*1.4,-t*1.4]:
   np0=P+delta;g=support(np0);d0=np0-C;cl=np.hypot(max(abs(d0@t)-length/2,0),max(abs(d0@n)-width/2,0));other=[np.linalg.norm(np0-np.array([a.location.x,-a.location.y]))for a in actors if a!=o]
   if g is None or cl<.60 or np.min(np.linalg.norm(D-np0,axis=1))<2.5 or (other and min(other)<.8):continue
   o.location.x=np0[0];o.location.y=-np0[1];o.location.z+=g-g0;ok=True;moved.append({'name':o.name,'oldLocation':old,'newLocation':list(o.location),'objectClearanceM':float(cl)});break
  assert ok,('actor clearance failed',o.name)
 bpy.context.view_layer.update()
 points=[C+a*t*length/2+b*n*width/2 for a in [-1.,0.,1.] for b in [-1.,0.,1.]];g=[support(x)for x in points]
 assert all(x is not None for x in g),(key,g)
 gy=float(np.median(g));delta=D-C;cc=np.hypot(np.maximum(abs(delta@t)-length/2,0),np.maximum(abs(delta@n)-width/2,0));assert cc.min()>2.6,cc.min()
 ledcol=np.array(M['cabinets'][key]['estimatedLinear']);panel=mat(key+' source warm display',tuple(ledcol*.64),.45,0,.48)
 # Frame with lit upper panel, unbranded and physically bounded.
 box(C,0,0,gy+.16,length,width,.16,base,key+' low chassis',.025)
 box(C,0,0,gy+.43,length-.035,width-.035,.48,brown if key=='tallYellow' else body,key+' lower cabinet',.025)
 if key=='tallYellow':
  # Source shows yellow upper display and lower metal/brown cabinet.
  low=gy+.72;upper=gy+h-.035
 else:
  low=gy+.46;upper=gy+h-.04
 box(C,0,0,(low+upper)/2,length-.06,width-.055,upper-low,side,key+' display housing',.017)
 # Two display panels visible from the promenade, no legible invented text.
 box(C,length/2-.025,0,(low+upper)/2,.030,width-.09,upper-low-.065,panel,key+' lit rear panel',.006)
 box(C,0,width/2-.025,(low+upper)/2,length-.09,.025,upper-low-.065,panel,key+' lit inland panel',.006)
 for a in [-1,1]:
  for b in [-1,1]:box(C,a*(length/2-.018),b*(width/2-.018),(low+upper)/2,.037,.037,upper-low,metal,key+f' display corner {a} {b}',.004)
 for y in [low,upper]:
  box(C,length/2,0,y,.045,width,.036,metal,key+' rear frame',.005);box(C,0,width/2,y,length,.045,.036,metal,key+' side frame',.005)
 box(C,0,0,gy+h,length+.08,width+.07,.065,teal if key=='nearYellow' else body,key+' cap',.012)
 # Muted generic lower panel seam and tiny casters, source-observed small trolley aesthetics.
 for a in [-1,1]:
  for b in [-1,1]:box(C,a*(length/2-.10),b*(width/2-.10),gy+.068,.11,.075,.12,base,key+' caster visual',.022)
 box(C,length/2+.004,0,gy+.36,.013,.28,.026,metal,key+' lower handle',.005)
 placements.append({'key':key,'centerXZ':C.tolist(),'groundY':gy,'heightM':h,'widthM':width,'lengthM':length,'allNineSupport':True,'minimumCameraCenterClearanceM':float(cc.min()),'estimatedColorLinear':ledcol.tolist()})
rep={'limits':'Two training-derived cabinet center/height visual fits, approximate width/side panels and modest emissive display appearance. Actual scene support and camera/anonymous actor clearance checked; no brand/contact/operation reconstruction.','placements':placements,'relocatedSyntheticActors':moved,'objects':names,'views':[]}
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
def W(p):return Vector((p[0],-p[2],p[1]))
def render(name):
 s.render.filepath=str(O/(name+'.png'));t0=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'seconds':time.time()-t0});(O/'yellow-cabinet-render-public.json').write_text(json.dumps(rep,indent=2))
c.location=W(Q['C']);c.rotation_euler=(W(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=Q['W'];s.render.resolution_y=Q['H'];c.data.lens=36*Q['F']/Q['W'];render('source57-all-fixtures')
# walking view from inland/behind, actual supported deck
z=np.array(G['fits']['nearYellow']['centerXZ']);e=z+t*5+n*4.5;gy=support(e);assert gy is not None;eye=np.array([e[0],gy+1.65,e[1]]);aim=np.array([z[0],gy+1.15,z[1]]);c.location=W(eye);c.rotation_euler=(W(aim)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=900;s.render.resolution_y=562;c.data.lens=36*620/1050;render('eye-all-fixtures')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-north-all-fixtures-1956.blend'))
