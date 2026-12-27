"""Rebuild the actual bounded side platform, wall cap and both railings as
one geometric cell. Direct ground atlas avoids rail occluders; fallback is
inferred stripe/stone continuation. Old overlapping landing and guards are
locally suppressed, but main upper path and downstairs geometry preserved.
Actual whole-photo reserve comparisons only; no production save."""
import bpy,numpy as np,json,time,math,sys,hashlib
mode=sys.argv[-1];assert mode in ("day","night")
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967';D=np.load(O/'stairwell-local-platform-private.npz')
c=D['origin'];axis=D['along'];norm=D['normal'];fit=D['fit'];near=D['nearLine'];far=D['farLine'];UF=D['nearFoot'];UT=D['nearTop'];FF=D['farFoot'];FT=D['farTop'];u0,u1=D['uBounds'];v0,v1=D['vBounds'];uf=(UF-c)@axis;farU=(FF-c)@axis;last=float(uf.max());ul=u0-.35;ur=last+.35;s=bpy.context.scene;cam=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
def g(u,v):return fit[0]+fit[1]*u+fit[2]*v
def xyz(u,v,y):
 p=c+u*axis+v*norm;p[1]=y;return p
def nearv(u):return float(np.polyval(near,u))
def farv(u):return float(np.polyval(far,u))
def endFar(u):
 t=np.clip((u-u1)/(ur-u1),0,1);return (1-t)*(farv(u)-.10)+t*2.40
raw=json.load(open(O/'stairwell-platform-scene-audit-private.json'));old=[]
for q in raw:
 hit=next((h for h in q['hits'] if h['normalZ']>.7 and q['expectedGround']-1<h['z']<q['expectedGround']+.75),None)
 if hit:old.append([q['u'],q['v'],hit['z']])
old=np.array(old)
def oldHeight(u,v):
 delta=np.linalg.norm(old[:,:2]-[u,v],axis=1);ii=np.argsort(delta)[:4]
 if delta[ii[0]]>.7:return g(u,v)
 w=1/np.maximum(delta[ii],.06)**2;return float(np.dot(w,old[ii,2])/sum(w))
def deckheight(u,v):
 t=np.clip((u0-u)/.35,0,1) if u<u0 else np.clip((u-u1)/(ur-u1),0,1)
 t=t*t*(3-2*t)
 # At right extension, actual measured near crest/rail stays fixed until
 # last post. Beyond it, smoothly return to known old neighboring floor.
 if u>u1 and v<.65:t*=np.clip((u-last)/.35,0,1)
 return g(u,v)*(1-t)+oldHeight(u,v)*t
new=[]
def mat(name,rgb,metal=0.,rough=.6,emission=.0):
 m=bpy.data.materials.new(name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');v=np.array(rgb)/255.;v=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4);bs.inputs['Base Color'].default_value=(*v,1);bs.inputs['Metallic'].default_value=metal;bs.inputs['Roughness'].default_value=rough;bs.inputs['Emission Color'].default_value=(*v,1);bs.inputs['Emission Strength'].default_value=emission;return m
stone=bpy.data.materials['1742 pale weathered masonry top wall'].copy();stone.name='1979 shared physical masonry '+mode
iron=bpy.data.materials['1703 charcoal observed powder coated guard'].copy();iron.name='1979 shared physical iron '+mode
steel=bpy.data.materials['1742 brushed steel stair center rail'].copy();steel.name='1979 shared physical steel '+mode
rodmat=bpy.data.materials['1703 slender dark metal infill'].copy();rodmat.name='1979 shared physical rail rods '+mode

buffers={}
def add(name,material,V,F):
 if name not in buffers:buffers[name]=[material,[],[]]
 m,v,f=buffers[name];base=len(v);v.extend([w(x)for x in V]);f.extend([tuple(base+i for i in q)for q in F])
def box(name,material,center,U,V,W,half):
 hx,hy,hz=half;points=[center+sx*hx*U+sy*hy*V+sz*hz*W for sz in [-1,1]for sy in [-1,1]for sx in [-1,1]]
 add(name,material,points,[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)])
up=np.array([0,1,0])
def tube(name,material,A,B,r,sides=10):
 T=B-A;d=np.linalg.norm(T)
 if d<1e-5:return
 T=T/d;U=np.cross(T,up)
 if np.linalg.norm(U)<.01:U=np.cross(T,axis)
 U/=np.linalg.norm(U);V=np.cross(T,U);p=[C+r*(np.cos(t)*U+np.sin(t)*V)for C in [A,B]for t in np.linspace(0,2*np.pi,sides,endpoint=False)]
 f=[(i,(i+1)%sides,(i+1)%sides+sides,i+sides)for i in range(sides)]
 f.extend([tuple(reversed(range(sides))),tuple(range(sides,2*sides))]);add(name,material,p,f)
def beam(name,material,A,B,width,depth):
 T=B-A;L=np.linalg.norm(T)
 if L<1e-5:return
 T/=L;U=axis-T*np.dot(axis,T);U/=np.linalg.norm(U);V=np.cross(T,U);box(name,material,(A+B)/2,U,V,T,[width/2,depth/2,L/2])
def rail(name,feet,tops,nearStyle):
 for j,(B,T)in enumerate(zip(feet,tops)):
  box(name+' foot plates',iron,B-up*.006,axis,norm,up,[.055,.060,.009])
  # A single broad black bent post, with a short near-vertical lower
  # profile and curved top toward the enclosed landing (actual photos).
  M=B+up*(T[1]-B[1])*.36+(T-B-np.dot(T-B,up)*up)*.18
  knee=M+(T-M)*.45
  beam(name+' broad black lower posts',iron,B,M,.086,.044)
  beam(name+' curved mid posts',iron,M,knee,.061,.035)
  beam(name+' continuous upper post',iron,knee,T,.048,.028)
  for sign in [-1,1]:tube(name+' mounting bolts',steel,B+axis*.035*sign,B+axis*.035*sign+up*.012,.007,6)
 for j in range(len(feet)-1):
  tube(name+' rounded top handrail',iron,tops[j],tops[j+1],.025,12)
  for f in [.13,.25,.37,.49,.61,.73,.85]:
   a=feet[j]+(tops[j]-feet[j])*f;b=feet[j+1]+(tops[j+1]-feet[j+1])*f
   tube(name+' thin infill rods',rodmat,a,b,.0085,8)

# Fit existing physical wall crest in the same local coordinates, preserving
# the previously selected structure. This is an isolated actual rail-shape
# diagnostic, not a claim the old elevation is correct.
rawmesh=json.load(open(O/'platform-mesh-1742source-constrainedlongrecessedstairandguard-private.json'));verts0={int(k):np.array(v)for k,v in rawmesh['positions'].items()};crest=[]
for ids,idx in zip(rawmesh['faces'],rawmesh['materialIndices']):
 if idx not in [3,4,10]:continue
 p=np.array([verts0[j]for j in ids]);mean=p.mean(0);u=(mean-c)@axis;v=(mean-c)@norm
 if -5.5<u<6.5 and abs(v)<.65 and p[:,1].max()>-3.2 and np.ptp(p[:,1])>.35:crest.append([float(u),float(p[:,1].max())])
crest=np.array(crest);bins=np.linspace(-5.5,6.5,45);old=[]
for a,b in zip(bins[:-1],bins[1:]):
 z=crest[(crest[:,0]>=a)&(crest[:,0]<b),1]
 if len(z):old.append([(a+b)/2,float(np.quantile(z,.85))])
old=np.array(old);assert len(old)>15
def base(u):return float(np.interp(u,old[:,0],old[:,1]))
U0=-4.5;U1=5.74
# Old continuous upper rail center at the left interface derived from
# its original dense mesh point profile, then apply exactly same warp.
def smooth0(t):
 t=np.clip(t,0,1);return t*t*(3-2*t)
def oldWarp(u,v,y):
 uw=smooth0((u+5.55)/2.55)*smooth0((6.55-u)/2.03)
 ww=uw*smooth0((v+.85)/.55)*smooth0((.5-v)/.15)
 return y+(g(u,0)-base(u))*ww*smooth0((y+3.85)/max(.3,base(u)+3.85))
F=[];T=[]
for j,u in enumerate(np.r_[U0,uf,U1]):
 v=nearv(u);B=xyz(float(u),v,g(u,v)+.023)
 if j in [0,len(uf)+1]:
  h=.84;lean=.10;du=0
 else:
  k=j-1;h=float(np.clip(UT[k,1]-UF[k,1],.73,.92));lean=float(np.clip((UT[k]-UF[k])@norm,-.15,.30));du=float(np.clip((UT[k]-UF[k])@axis,-.12,.12))
 T0=xyz(float(u)+du,v+lean,B[1]+h)
 if 0<j<len(uf)+1:B=UF[j-1].copy();B[1]=g(u,v)+.023;T0=UT[j-1].copy();T0[1]+=B[1]-UF[j-1,1]
 if j==0:
  vv=-.100;B=xyz(u,vv,oldWarp(u,vv,-2.46));T0=xyz(u,vv,oldWarp(u,vv,-1.67)-.018)
 if j==len(uf)+1:
  vv=-.17;B=xyz(u,vv,g(u,vv)+.023);T0=xyz(u,vv+.15,g(u,vv)+.78)
 F.append(B);T.append(T0)
rail('1978 connected measured near guard',np.array(F),np.array(T),True)
# Continuous physical pale coping beneath the guard, bridging the old
# wall's negative-v edge and source-measured foot line. Taper at left.
for a,b in zip(np.linspace(U0,U1,44)[:-1],np.linspace(U0,U1,44)[1:]):
 V=[]
 for u in (a,b):
  ww=smooth0((u-U0)/1.2);vv=nearv(u)
  z=g(u,vv)*ww+oldWarp(u,-.1,base(u))*(1-ww)
  V.extend([xyz(u,vv-.29,z-.10),xyz(u,vv+.12,z-.10),xyz(u,vv+.12,z+.026),xyz(u,vv-.29,z+.026)])
 add('1978 continuous stone coping',stone,V,[(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)])

# The same measured plane patch fills formerly unoccupied support samples.
# Height is 12 mm above old locally warped deck (under fit uncertainty),
# preventing z-fighting without a visibly raised lip.
floorMat=bpy.data.materials.new('1979 shared inferred relightable stone albedo '+mode);floorMat.use_nodes=True;n=floorMat.node_tree.nodes;n.clear();L=floorMat.node_tree.links
tex=n.new('ShaderNodeTexImage');tex.image=bpy.data.images.load(str(O/'stairwell-shared-mode-inferred-albedo-private.png'));tex.extension='EXTEND'
relief=n.new('ShaderNodeTexImage');relief.image=bpy.data.images.load(str(O/'stairwell-shared-mode-inferred-relief-private.png'));relief.image.colorspace_settings.name='Non-Color';relief.extension='EXTEND'
bs=n.new('ShaderNodeBsdfPrincipled');L.new(tex.outputs['Color'],bs.inputs['Base Color']);bs.inputs['Roughness'].default_value=.83;bs.inputs['Metallic'].default_value=0.;bs.inputs['Emission Strength'].default_value=0.
bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.25;bump.inputs['Distance'].default_value=.018;L.new(relief.outputs['Color'],bump.inputs['Height']);L.new(bump.outputs['Normal'],bs.inputs['Normal']);out=n.new('ShaderNodeOutputMaterial');L.new(bs.outputs[0],out.inputs['Surface'])

us=np.linspace(u0,u1,65);vs=np.linspace(0,1,35);P=[];UV=[]
for u in us:
 a=nearv(u)+.08;b=farv(u)+.06
 for f in vs:
  v=a+(b-a)*f;P.append(w(xyz(u,v,g(u,v)+.012)));UV.append(((u-u0)/(u1-u0),(v-v0)/(v1-v0)))
faces=[(j*len(vs)+i,(j+1)*len(vs)+i,(j+1)*len(vs)+i+1,j*len(vs)+i+1)for j in range(len(us)-1)for i in range(len(vs)-1)]
mesh=bpy.data.meshes.new('1978 measured side platform continuous floor');mesh.from_pydata(P,[],faces);mesh.update();uv=mesh.uv_layers.new(name='Fixed source ground atlas');vi=np.array([l.vertex_index for l in mesh.loops],np.int32);uv.data.foreach_set('uv',np.array(UV,np.float32)[vi].ravel());floor=bpy.data.objects.new('1978 complete measured side platform floor',mesh);s.collection.objects.link(floor);floor.data.materials.append(floorMat);new.append(floor)
# Far guard follows separate measured post centers, widening the retained
# floor to the actual 3.7–3.8m. Illustrative termination at local boundary.
ff=[];tt=[]
for j,u in enumerate(np.r_[u0,farU,u1]):
 v=farv(u);B=xyz(u,v,g(u,v)+.026);T=xyz(u,v-.14,B[1]+.76)
 if 0<j<len(farU)+1:
  B=FF[j-1].copy();B[1]=g(u,v)+.026;T=FT[j-1].copy();T[1]+=B[1]-FF[j-1,1]
 ff.append(B);tt.append(T)
rail('1978 measured far guard',np.array(ff),np.array(tt),False)
# Far coping physically supports the edge and guard foot.
for a,b in zip(us[:-1],us[1:]):
 V=[]
 for u in (a,b):
  v=farv(u);z=g(u,v)
  V.extend([xyz(u,v-.12,z-.12),xyz(u,v+.16,z-.12),xyz(u,v+.16,z+.025),xyz(u,v-.12,z+.025)])
 add('1978 continuous far stone coping',stone,V,[(0,1,2,3),(4,7,6,5),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0)])
railFeet=np.r_[F,ff];railTops=np.r_[UT,tt]

for name,(m,V,F)in buffers.items():
 me=bpy.data.meshes.new(name);me.from_pydata(V,[],F);me.update();ob=bpy.data.objects.new(name,me);s.collection.objects.link(ob);me.materials.append(m);new.append(ob)
# Reuse existing geometry and UVs, move upper boundary and deck continuously.
# This avoids shader cut discontinuities from overlapping three old layers.
def smooth(t):
 t=np.clip(t,0,1);return t*t*(3-2*t)
def uweight(u):return smooth((u+5.55)/2.55)*smooth((6.55-u)/2.03)
def cdelta(u):
 return g(u,0)-base(u)
meshPairs=[]
for name in ['1703 source-bounded stair and connected landing','1742 source-constrained long recessed stair and guard','1656 upper path scoped to fitted landward edge']:
 ob=bpy.data.objects[name];orig=ob.data;me=orig.copy();inv=ob.matrix_world.inverted();fixed=set()
 if name.startswith('1742'):
  for p in me.polygons:
   if p.material_index in (6,8,9):fixed.update(p.vertices)
 moved=[]
 for vert in me.vertices:
  if vert.index in fixed:continue
  q=ob.matrix_world@vert.co;p=np.array([q.x,q.z,-q.y]);u=(p-c)@axis;v=(p-c)@norm;y=p[1]
  if name.startswith('1742'):
   # Leave the floor, wall signs and vent recesses fixed; lower only
   # upper wall crest and connected rail. Full shift at the old crest.
   ww=uweight(u)*smooth((v+.85)/.55)*smooth((.5-v)/.15)
   h=smooth((y+3.85)/max(.3,base(u)+3.85))
   delta=cdelta(u)*ww*h
  elif name.startswith('1703'):
   # Landing at -2.68 m with local measured height; preserve lower risers.
   ww=uweight(u)*smooth((v+.65)/.38)*smooth((4.25-v)/.8)
   delta=(g(u,v)+2.68)*ww*smooth((y+3.65)/.85)
  else:
   # Main upper path mesh is the overlapping sloping surface. Bring
   # its measured core to the fitted plane and blend outside the cell.
   ww=uweight(u)*smooth((v+.95)/.95)*smooth((4.55-v)/1.25)
   delta=(g(u,v)-y)*ww
  if abs(delta)>1e-5:
   q.z+=float(delta);vert.co=inv@q;moved.append(float(delta))
 me.update();meshPairs.append((ob,orig,me))
 print('HEIGHT WARP',name,len(moved),min(moved,default=0),max(moved,default=0),flush=True)
records=[]
def gate_material(ob,index,kind):
 old=ob.material_slots[index].material
 if old is None or not old.use_nodes:return
 m=old.copy();m.name='1974 local platform structural gate '+old.name;n=m.node_tree.nodes;l=m.node_tree.links;out=n.get('Material Output')
 if not out or not out.inputs['Surface'].links:return
 orig=out.inputs['Surface'].links[0].from_socket
 pos=n.new('ShaderNodeNewGeometry').outputs['Position']
 def calc(op,a,b):
  q=n.new('ShaderNodeMath');q.operation=op
  for j,v in enumerate([a,b]):
   if hasattr(v,'node'):l.new(v,q.inputs[j])
   else:q.inputs[j].default_value=float(v)
  return q.outputs[0]
 def dot(v,vec):
  q=n.new('ShaderNodeVectorMath');q.operation='DOT_PRODUCT';l.new(v,q.inputs[0]);q.inputs[1].default_value=w(vec);return q.outputs['Value']
 d=n.new('ShaderNodeVectorMath');d.operation='SUBTRACT';l.new(pos,d.inputs[0]);d.inputs[1].default_value=w(c);u=dot(d.outputs['Vector'],axis);v=dot(d.outputs['Vector'],norm);sep=n.new('ShaderNodeSeparateXYZ');l.new(pos,sep.inputs[0]);z=sep.outputs['Z']
 def mul(a,b):return calc('MULTIPLY',a,b)
 def add(a,b):return calc('ADD',a,b)
 def sub(a,b):return calc('SUBTRACT',a,b)
 def gt(a,b):return calc('GREATER_THAN',a,b)
 def lt(a,b):return calc('LESS_THAN',a,b)
 nearV=add(mul(u,float(near[0])),float(near[1]));farV=add(mul(u,float(far[0])),float(far[1]));gY=add(add(mul(u,float(fit[1])),mul(v,float(fit[2]))),float(fit[0]))
 t=calc('MINIMUM',calc('MAXIMUM',mul(sub(u,u1),1/(ur-u1)),0),1)
 farBound=add(mul(sub(1,t),sub(farV,.10)),mul(t,2.4))
 wide=mul(gt(u,ul),lt(u,ur));inside=mul(wide,mul(gt(v,add(nearV,.10)),lt(v,farBound)))
 nearBand=mul(mul(gt(u,U0),lt(u,U1)),mul(gt(v,sub(nearV,.55)),lt(v,add(nearV,.40))))
 if kind=='floor':mask=mul(inside,gt(z,sub(gY,.12)))
 elif kind=='guard':
  farOld=mul(mul(gt(u,u0-.25),lt(u,u1+.2)),mul(gt(v,2.48),lt(v,3.52))) if ob.name.startswith('1703') else 0
  mask=mul(calc('MAXIMUM',nearBand,farOld),gt(z,-3.22))
 elif kind=='wall':mask=mul(nearBand,gt(z,add(gY,.055)))
 else:mask=mul(inside,mul(gt(v,add(nearV,.3)),gt(z,sub(gY,.08))))
 tr=n.new('ShaderNodeBsdfTransparent');mx=n.new('ShaderNodeMixShader');l.new(mask,mx.inputs[0]);l.new(orig,mx.inputs[1]);l.new(tr.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],out.inputs['Surface']);records.append((ob,index,old,m,kind))

for name in ['1703 source-bounded stair and connected landing','1742 source-constrained long recessed stair and guard']:
 ob=bpy.data.objects.get(name)
 for i,slot in enumerate(ob.material_slots):
  m=slot.material.name if slot.material else ''
  if 'guard'in m.lower()or'infill'in m.lower():gate_material(ob,i,'guard')
# Actual source reserve camera crop larger than existing sign test, from fixed
# new structural cell plus actual wall region; no target image in fit.
# Same visible old/current structure, actual walking eye-height at three
# independently chosen physical positions; no screenshot-trained camera.
from mathutils import Vector
orig=(cam.location.copy(),cam.rotation_euler.copy(),cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y)
settings={k:getattr(s.render,k)for k in ['resolution_x','resolution_y','resolution_percentage','use_border','use_crop_to_border','pixel_aspect_x','pixel_aspect_y','use_simplify','use_persistent_data','filepath']}
cycles={k:getattr(s.cycles,k)for k in ['samples','adaptive_threshold','use_denoising','texture_limit_render','use_light_tree']}
world=(s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution)
s.cycles.samples=20;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
s.render.resolution_x=650;s.render.resolution_y=430;s.render.resolution_percentage=100;s.render.pixel_aspect_x=s.render.pixel_aspect_y=1;s.render.use_border=s.render.use_crop_to_border=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=25
def variant(on):
 for ob in new:ob.hide_render=not on;ob.hide_set(not on)
 for ob,origMesh,newMesh in meshPairs:ob.data=newMesh if on else origMesh
 for ob,i,old,mm,k in records:ob.material_slots[i].material=mm if on else old
 bpy.context.view_layer.update()
def floor(u,v,expected):
 pos=w(xyz(u,v,expected+2.2));direction=Vector((0,0,-1));deps=bpy.context.evaluated_depsgraph_get()
 for k in range(20):
  hit,loc,normal,ind,ob,matr=s.ray_cast(deps,pos,direction,distance=6)
  if not hit:break
  if normal.z>.5 and abs(loc.z-expected)<1.3 and ('guard' not in ob.name.lower()) and (ob.name.startswith(('1656','1703','1742','1978'))):return float(loc.z),ob.name
  pos=loc+direction*.008
 return None,None
expectedOriginal=json.load(open(O/'stairwell-dusk-prior-original-mode-material-audit-public.json'))['objects']
expectedSelected=json.load(open(O/'stairwell-dusk-selected-original-mode-material-audit-public.json'))['objects']
def meshhash(ob):
 P=np.array([ob.matrix_world@v.co for v in ob.data.vertices],dtype='<f4');idx=np.array([l.vertex_index for l in ob.data.loops],dtype='<i4');return hashlib.sha256(P.tobytes()+idx.tobytes()).hexdigest()
variant(False)
for row in expectedOriginal:assert meshhash(bpy.data.objects[row['object']])==row['meshHashSHA256'],row['object']
variant(True)
for row in expectedSelected:assert meshhash(bpy.data.objects[row['object']])==row['meshHashSHA256'],row['object']
geometryHashes={ob.name:meshhash(ob)for ob in new}
audit={'geometryHashes':geometryHashes,'exactOriginalAndSelectedThreeHashMatches':True,'mode':mode,'limits':'Actual 3D translated eye-height views and local support tests; camera follows rendered floor for each candidate. Outer constraints and actual navigation integration not yet guaranteed.','walks':[],'support':[]}
for on in (False,True):
 variant(on)
 for v in [.32,1.1,2.3,3.15]:
  for u in np.linspace(-2.7,3,24):
   h,name=floor(float(u),v,g(u,v));audit['support'].append({'variant':'current' if on else 'prior','u':float(u),'v':v,'height':h,'expected':g(u,v),'object':name})
 for idx,(u,v,low) in enumerate([(-1.55,1.4,False),(.85,1.4,False),(1.0,-1.60,True)]):
  target=-6.17 if low else g(u,v);h,name=floor(u,v,target);h=target if h is None else h
  C=xyz(u,v,h+1.65);direction=(norm*.8-axis*.3) if low else (-norm*.48+axis*.88);direction[1]=.08 if low else -.15
  cam.location=w(C);cam.rotation_euler=w(direction).to_track_quat('-Z','Y').to_euler();bpy.context.view_layer.update();s.render.filepath=str(O/f'stairwell-{mode}-shared-deck-walk{idx}-{"current" if on else "prior"}-private.png')
  t=time.time();bpy.ops.render.render(write_still=True);audit['walks'].append({'index':idx,'variant':'current' if on else 'prior','ground':h,'groundObject':name,'eyeHeight':1.65,'seconds':time.time()-t})
cam.location,cam.rotation_euler,cam.data.lens,cam.data.sensor_width,cam.data.sensor_fit,cam.data.shift_x,cam.data.shift_y=orig
for k,v in settings.items():setattr(s.render,k,v)
for k,v in cycles.items():setattr(s.cycles,k,v)
s.world.cycles.sampling_method,s.world.cycles.sample_map_resolution=world
variant(True)
s['1979 shared physical mode deck candidate']='Local measured crest and continuous physical guard with blended original adjoining structure. Explicitly inferred relightable stone and end transition. Actual reserve and walking tests required.'
(O/f'stairwell-{mode}-shared-deck-walk-public.json').write_text(json.dumps(audit,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-stairwell-shared-deck-1979-trial.blend'))
