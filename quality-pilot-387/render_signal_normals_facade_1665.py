"""Correct verified reversed map and upper-floor normals; test coherent
physical facade bodies instead of sparse distorted image fragments.
Building footprints and limited stereo shifts retained. Window patterns,
stone courses and scaffold coverings are source-informed approximations."""
import bpy,bmesh,numpy as np,json,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';D=J/'signal-near-facade-candidate-1653';O=J/'signal-normals-facade-actual-1665';O.mkdir(exist_ok=True);s=bpy.context.scene
src=(p/'render_signal_compact_context_1651.py').read_text();exec(compile(src[src.index('def world('):src.index('# World grade backing')],'physical helpers','exec'))
# Geometry normals actually audited, UV and materials preserved by bmesh.
repNormals={}
def fix(name,kind):
 ob=bpy.data.objects.get(name)
 if ob is None:return
 me=ob.data;bm=bmesh.new();bm.from_mesh(me);bm.normal_update();before={'up':sum(f.normal.z>.2 for f in bm.faces),'down':sum(f.normal.z<-.2 for f in bm.faces),'walls':sum(abs(f.normal.z)<=.2 for f in bm.faces)}
 if kind=='up':flip=[f for f in bm.faces if f.normal.z<-.2]
 else:flip=[f for f in bm.faces if f.normal.z<-.2 or abs(f.normal.z)<=.2] # map meshes from earlier checked source convention
 bmesh.ops.reverse_faces(bm,faces=flip);bm.normal_update();after={'up':sum(f.normal.z>.2 for f in bm.faces),'down':sum(f.normal.z<-.2 for f in bm.faces),'walls':sum(abs(f.normal.z)<=.2 for f in bm.faces)};bm.to_mesh(me);bm.free();me.update();repNormals[name]={'facesFlipped':len(flip),'before':before,'after':after}
fix('1656 continuous graded mapped terrain','up');fix('1656 upper path scoped to fitted landward edge','up');fix('1651 mapped city proxy context','map')
# Recheck source-derived exact near-context body faces arranged as
# continuous masonry with deep windows and trim. Atlas patches remain
# private and available as alternative, but are not visibly projected.
old=bpy.data.objects['1656 three mapped near historic-context bodies'];old.hide_render=True;old.hide_set(True)
q=json.load(open(D/'near-facades-public.json'));V=[];F=[];M=[];mats=[]
def material(name,rgb,rough=.8,metal=0.):
 mt=m0('1665 '+name,rgb,rough,metal);mats.append(mt);return len(mats)-1
stone=material('warm gray heritage limestone',(.44,.36,.29));trim=material('carved pale limestone trim',(.52,.44,.36));darkstone=material('shadowed limestone plinth',(.29,.24,.20));glass=material('historical dark glass',(.045,.059,.071),.24,.15);sash=material('dark painted metal sash',(.12,.10,.08),.43,.15);roof=material('unobserved warm gray roof',(.22,.20,.18),.85);litglass=material('inferred warm interior behind glass',(.28,.20,.10),.32);mat=mats[litglass].node_tree.nodes.get('Principled BSDF');mat.inputs['Emission Color'].default_value=(.62,.32,.12,1);mat.inputs['Emission Strength'].default_value=.55
wrap=material('observed blue-gray construction fabric',(.31,.37,.43),.9);wrapSeam=material('construction fabric subtle horizontal seam',(.24,.29,.35),.91);blue=material('blue construction perimeter barrier',(.025,.12,.25),.65);blueTrim=material('covered facade support seam',(.09,.15,.22),.82)
for i in [stone,trim,darkstone,roof,wrap,wrapSeam,blue]:noise_bump(mats[i],30,.22,.018)
rng=np.random.default_rng(1665);facesCounts={}
def add(v,f,mi):
 i=len(V);V.extend(v);F.extend([[i+j for j in t]for t in f]);M.extend([mi]*len(f))
def wall_quad(a,b,y0,y1,z0,m): # segment endpoints, y range, face normal offset already in endpoints
 if y1<=y0+.001 or np.linalg.norm(b-a)<.001:return
 # World XZ polygon CCW outward is right normal; invert original
 # A,B,Btop winding to face outward.
 v=[[a[0],y0,a[1]],[b[0],y0,b[1]],[b[0],y1,b[1]],[a[0],y1,a[1]]];add(v,[(0,2,1),(0,3,2)],m)
def facade_face(a,b,base,top,nfloor,style):
 d=b-a;length=np.linalg.norm(d);u=d/length;n=np.array([u[1],-u[0]])
 def pt(x,z):return a+u*x+n*z
 def rect(x0,x1,y0,y1,z,m):wall_quad(pt(x0,z),pt(x1,z),y0,y1,z,m)
 def extrude_strip(x0,x1,y0,y1,z0,z1,m):
  rect(x0,x1,y0,y1,z1,m)
  aa=pt(x0,z0);bb=pt(x1,z0);cc=pt(x1,z1);dd=pt(x0,z1)
  add([[aa[0],y1,aa[1]],[bb[0],y1,bb[1]],[cc[0],y1,cc[1]],[dd[0],y1,dd[1]]],[(0,1,2),(0,2,3)],m)
  add([[aa[0],y0,aa[1]],[bb[0],y0,bb[1]],[cc[0],y0,cc[1]],[dd[0],y0,dd[1]]],[(0,2,1),(0,3,2)],m)
 def window(xc,w,y0,y1):
  a0=xc-w/2;b0=xc+w/2;mi=litglass if rng.random()<.18 else glass;rect(a0,b0,y0,y1,-.18,mi)
  # Physical returns and thin frames on the outer wall plane.
  for x0 in [a0,b0]:
   p0=pt(x0,-.18);p1=pt(x0,0);wall_quad(p0,p1,y0,y1,0,shadow)
  extrude_strip(a0-.13,b0+.13,y0-.10,y0,0,.17,trim);extrude_strip(a0-.16,b0+.16,y1,y1+.12,0,.13,trim)
  rect(a0-.13,a0,y0,y1,.032,trim);rect(b0,b0+.13,y0,y1,.032,trim);rect(xc-.045,xc+.045,y0,y1,-.17,sash);rect(a0,b0,y0+(y1-y0)*.58-.033,y0+(y1-y0)*.58+.033,-.17,sash)
 shadow=darkstone
 if style=='covered':
  # Observed facade 1 has a blue-gray fabric/cover with horizontal
  # seams in actual source atlas; top beige wall and small windows,
  # blue lower protection panels visible from source viewpoints.
  ybase=base+2.1;ytop=min(top-6.,29.0);rect(0,length,base,ybase,.08,blue)
  for y in np.arange(base,ybase,.55):extrude_strip(0,length,y,y+.027,.08,.12,blueTrim)
  rect(0,length,ybase,ytop,0,wrap)
  for y in np.arange(ybase,ytop,.72):extrude_strip(0,length,y,y+.032,0,.028,wrapSeam)
  for x0 in np.arange(.1,length,2.6):rect(x0,min(length,x0+.035),ybase,ytop,.03,wrapSeam)
  base=ytop;nfloor=max(1,int(round((top-base)/3.5)))
 floorh=(top-base-.55)/max(nfloor,1);bay=max(1,int(round(length/(3.05 if style!='covered'else 3.00))));w=length/bay
 for j in range(nfloor):
  y0=base+j*floorh;y1=y0+floorh;lo=y0+floorh*.25;hi=y0+floorh*.79
  # Continuous stone between floors and true opening segmentation.
  rect(0,length,y0,lo,0,stone if j else darkstone);rect(0,length,hi,y1,0,stone)
  for i in range(bay):
   c=(i+.5)*w;ww=min(w*.54,1.75);left=c-ww/2;right=c+ww/2
   rect(i*w,left,lo,hi,0,stone);rect(right,(i+1)*w,lo,hi,0,stone);window(c,ww,lo,hi)
  if j>0:extrude_strip(0,length,y0-.07,y0+.10,0,.18 if style!='covered'else .06,trim)
  if style!='covered' and j%2==0:
   for i in range(1,bay):rect(i*w-.09,i*w+.09,lo-.1,hi+.1,.035,trim)
 rect(0,length,top-.55,top,0,stone);extrude_strip(0,length,top-.53,top-.30,0,.25,trim);extrude_strip(0,length,top-.14,top,0,.14,trim)
def roof_ear(poly,top):
 idx=list(range(len(poly)))
 def cross(a,b):return a[0]*b[1]-a[1]*b[0]
 def inside(p,a,b,c):return min(cross(b-a,p-a),cross(c-b,p-b),cross(a-c,p-c))>=-1e-8
 while len(idx)>3:
  changed=False
  for j,i in enumerate(idx):
   ia,ib,ic=idx[j-1],i,idx[(j+1)%len(idx)];a,b,c=poly[[ia,ib,ic]]
   if cross(b-a,c-b)<=1e-8 or any(inside(poly[k],a,b,c)for k in idx if k not in (ia,ib,ic)):continue
   add([[a[0],top,a[1]],[b[0],top,b[1]],[c[0],top,c[1]]],[(0,2,1)],roof);idx.pop(j);changed=True;break
  if not changed:break
 if len(idx)==3:add([[poly[i,0],top,poly[i,1]]for i in idx],[(0,2,1)],roof)
for building in q['buildings']:
 wid=building['way'];poly=np.array(building['candidateFootprintXZ']);base=-5.58;top=building['inferredRoofY'];start=len(F)
 if np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1))<0:poly=poly[::-1]
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  if np.linalg.norm(b-a)<.2:continue
  facade_face(a,b,base,top,7 if wid=='1156865542'else 6,'covered'if wid=='1156865544'else 'stone')
 roof_ear(poly,top);facesCounts[wid]=len(F)-start
ob=mesh('1665 physical coherent near-context facade bodies',V,F,M,mats)
# Source actual context: new facade candidate and normals tested with
# same already validated street/life geometry. Do not assert precise
# historical window count or exact scaffold condition.
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];U=np.load(J/'west-full-ground-hires-1573/full-west-ground-mesh-private.npz');vv=U['V'].reshape(len(U['stations']),len(U['lateral']),3);ss=U['stations'];qq=np.array([np.interp(245,ss,vv[:,16,i])for i in range(3)]);qq[1]+=.035
cases={'source65-life':(C[65],np.array([191.,-5.5,546.8]),850),'source62-life':(C[62],np.array([191.5,-4.1,518.]),720),'upper-eye-245':(qq+[0,1.65,0],qq+[-20,-1.,6],750)}
rep={'normalsAuditAndCorrection':repNormals,'physicalFacadeTrianglesByMapBuilding':facesCounts,'limits':'Normals corrected by known source terrain/wall winding conventions. Facade windows, masonry and construction fabric are physically authored source-informed approximate patterns, not surveyed or verified exact count. Sparse misregistered photographic fragments are suppressed for coherent candidate. Existing street/people/trees unchanged.','views':[]}
(O/'normals-facade-public.json').write_text(json.dumps(rep,indent=2));cam=s.camera;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';s.cycles.samples=12;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.render.resolution_x=1080;s.render.resolution_y=720;s.render.use_persistent_data=False
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['source65-life','upper-eye-245']
for k in keys:
 c,t,F0=cases[k];cam.location=world(c);cam.rotation_euler=(world(t)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*F0/1080;s.render.filepath=str(O/(k+'.png'));a=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'id':k,'seconds':time.time()-a});(O/'normals-facade-public.json').write_text(json.dumps(rep,indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-normals-facade-1665.blend'))
