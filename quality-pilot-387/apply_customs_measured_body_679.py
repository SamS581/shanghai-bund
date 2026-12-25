"""Replace the inaccurate generic Customs box with shared measured facade
geometry. Full front width and north depth from training-only fits; actual
east/north/south radiance mapped on solid walls and recessed window strips.
Roof/back/south hidden surfaces remain explicitly inferred. Alternative
lighting stays reversible. No source file from a held-out pose is loaded."""
import bpy,bmesh,numpy as np,json,math
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'customs-front-661';s=p/'customs-side-672'
m=json.load(open(d/'main-facade-663-report-private.json'));b=json.load(open(d/'main-body-corners-671-private.json'));wn=json.load(open(s/'north-side-axes-673-private.json'));ws=json.load(open(s/'south-side-strip-675-private.json'));we=json.load(open(d/'window-axes-662-private.json'));widths=json.load(open(d/'window-strip-widths-669-private.json'));nm=json.load(open(s/'north-facade-674-report-private.json'));sm=json.load(open(s/'south-partial-676-report-private.json'));bands=json.load(open(s/'body-bands-678-report-private.json'))
C=np.array(m['planeCenterXZ']);ang=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(ang),np.sin(ang)]);N=np.array([np.sin(ang),-np.cos(ang)]);cb=Vector((C[0],-C[1],0));eb=Vector((E[0],-E[1],0));nb=Vector((N[0],-N[1],0));n0,n1=b['alongRangeM'];e0,e1=wn['rearEMedian'],b['cornerPlaneOffsetM'];y0,y1=-3.4,36.6
stone=(.25,.205,.182);dark=(.033,.028,.025)
def W(e,n,y):return tuple(cb+eb*float(e)+nb*float(n)+Vector((0,0,float(y))))
def worldpos(e,n,y):return Vector(W(e,n,y))
def mathnode(n,l,op,a,b):
 q=n.new('ShaderNodeMath');q.operation=op
 for j,v in enumerate([a,b]):
  if isinstance(v,(float,int)):q.inputs[j].default_value=v
  else:l.new(v,q.inputs[j])
 return q.outputs[0]
def add_atlas(ma,file,along,ar,hr,tag,weight):
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');base=out.inputs['Surface'].links[0].from_socket
 geo=n.new('ShaderNodeNewGeometry');sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';l.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=cb
 dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';l.new(sub.outputs[0],dot.inputs[0]);dot.inputs[1].default_value=along
 sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);uv=n.new('ShaderNodeCombineXYZ')
 u=mathnode(n,l,'DIVIDE',mathnode(n,l,'SUBTRACT',dot.outputs['Value'],ar[0]),ar[1]-ar[0]);v=mathnode(n,l,'DIVIDE',mathnode(n,l,'SUBTRACT',sep.outputs['Z'],hr[0]),hr[1]-hr[0]);l.new(u,uv.inputs[0]);l.new(v,uv.inputs[1])
 t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(file),check_existing=True)
 if not t.image.packed_file:t.image.pack()
 t.extension='CLIP';t.interpolation='Linear';l.new(uv.outputs[0],t.inputs[0]);em=n.new('ShaderNodeEmission');l.new(t.outputs['Color'],em.inputs[0]);v=n.new('ShaderNodeValue');v.name='679 '+tag+' dusk';v.outputs[0].default_value=0;v['targetDuskWeight']=weight
 x=mathnode(n,l,'MULTIPLY',t.outputs['Alpha'],v.outputs[0]);q=n.new('ShaderNodeMixShader');l.new(x,q.inputs[0]);l.new(base,q.inputs[1]);l.new(em.outputs[0],q.inputs[2]);l.new(q.outputs[0],out.inputs['Surface'])
def make_mat(name,color,glass=False):
 ma=bpy.data.materials.new('679 '+name);ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*color,1);bs.inputs['Roughness'].default_value=.28 if glass else .78;bs.inputs['Specular IOR Level'].default_value=.28
 if not glass:
  coord=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=48;noise.inputs['Detail'].default_value=2.5;l.new(coord.outputs['Object'],noise.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.11;bump.inputs['Distance'].default_value=.013;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal'])
 night=n.new('ShaderNodeValue');night.name='679 inferred night wash';night.outputs[0].default_value=0.;night['nightWeight']=.48 if not glass else .015;l.new(night.outputs[0],bs.inputs['Emission Strength']);bs.inputs['Emission Color'].default_value=(.54,.19,.022,1) if not glass else (.22,.13,.055,1)
 return ma
def observed_mat(name,face,glass=False):
 ma=make_mat(name,dark if glass else stone,glass)
 if face=='east':
  add_atlas(ma,d/'main-facade-663-rgba.png',nb,m['alongRangeM'],m['heightRangeM'],'east primary',.92)
  add_atlas(ma,s/'east-bands-678-rgba.png',nb,bands['east']['alongRangeM'],bands['east']['heightRangeM'],'east bands',.76)
 if face=='north':
  add_atlas(ma,s/'north-facade-674-rgba.png',eb,nm['eastRangeM'],nm['heightRangeM'],'north primary',.92)
  add_atlas(ma,s/'north-bands-678-rgba.png',eb,bands['north']['alongRangeM'],bands['north']['heightRangeM'],'north bands',.76)
 if face=='south':add_atlas(ma,s/'south-partial-676-rgba.png',eb,sm['eastRangeM'],sm['heightRangeM'],'south partial',.78)
 return ma
# Minimal actual solid facade material families. New side unknown modes use
# modeled stone and dark real-window geometry, not a relit photograph.
stones={face:observed_mat(face+' stone',face) for face in ('east','north','south','west')}
glasses={face:observed_mat(face+' glazing',face,True) for face in ('east','north','south')}
trim=make_mat('limestone cornice',(.28,.235,.205));frame=make_mat('dark metal window frames',(.075,.064,.051),True);roof=make_mat('roof stone',(.17,.15,.14))
# Existing generic wall is physically wrong and hides the actual façade.
old=bpy.data.objects.get('solid building 178407318');assert old
old.hide_render=True;old.hide_viewport=True;old['bund_replaced_by_physical']=True
# Old flat east plates. Move full width and plane using existing authored UVs,
# preserving top and lower real texture fallback. Cut actual seven opening
# rectangles instead of recessing the old projected window locations.
ns=we['alongCenterM']+np.array([-2*we['internalBaySpacingM']-we['outerBaySpacingM'],-2*we['internalBaySpacingM'],-we['internalBaySpacingM'],0,we['internalBaySpacingM'],2*we['internalBaySpacingM'],2*we['internalBaySpacingM']+we['outerBaySpacingM']]);half=np.array(widths['perStripWidthsM'])*.5*.90
eastwin=[(float(a-h),float(a+h),we['bottomY'],we['topY']) for a,h in zip(ns,half)]
reports=[]
for part in [0,1]:
 o=bpy.data.objects[f'landmark 178407318 part {part}'];me=o.data;M=o.matrix_world.copy();inv=M.inverted();bm=bmesh.new();bm.from_mesh(me)
 for v in bm.verts:v.co=M@v.co
 nn=[float((v.co-cb).dot(nb)) for v in bm.verts];l0,l1=min(nn),max(nn);front=e1+.035+.055*part
 for v,n0p in zip(bm.verts,nn):
  new=n0+(n0p-l0)/(l1-l0)*(n1-n0);v.co+=nb*(new-n0p)+eb*(front-(v.co-cb).dot(eb))
 for x in sorted(set([m['alongRangeM'][0],m['alongRangeM'][1]]+[q for a in eastwin for q in a[:2]])):
  bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.0001,plane_co=cb+nb*x,plane_no=nb)
 for y in [b['heightRangeM'][0],we['bottomY'],we['topY'],b['heightRangeM'][1]]:
  bmesh.ops.bisect_plane(bm,geom=list(bm.verts)+list(bm.edges)+list(bm.faces),dist=.0001,plane_co=(0,0,y),plane_no=(0,0,1))
 # Real texture visible on actual flanks, not stuck underneath old box.
 oldmat=me.materials[0];ma=oldmat.copy();ma.name=f'landmark 679 east observed remapped {part}';me.materials.append(ma);matidx=len(me.materials)-1
 add_atlas(ma,d/'main-facade-663-rgba.png',nb,m['alongRangeM'],m['heightRangeM'],'east actual',.95)
 add_atlas(ma,s/'east-bands-678-rgba.png',nb,bands['east']['alongRangeM'],bands['east']['heightRangeM'],'east bands',.76)
 remove=[]
 for f in bm.faces:
  c=f.calc_center_median();n=(c-cb).dot(nb);y=c.z
  if any(a+.0001<n<z-.0001 and yb+.0001<y<yt-.0001 for a,z,yb,yt in eastwin):remove.append(f)
  else:f.material_index=matidx
 bmesh.ops.delete(bm,geom=remove,context='FACES_ONLY')
 for v in bm.verts:v.co=inv@v.co
 bm.to_mesh(me);bm.free();me.update();reports.append({'part':part,'oldAlongRangeM':[l0,l1],'newAlongRangeM':[n0,n1],'removedWindowFaces':len(remove)})
# New mesh batches for wall cells, opening reveals and actual five side strips.
V={};F={}
def quad(label,mat,P):
 key=(label,mat.name);vs=V.setdefault(key,[]);fs=F.setdefault(key,[]);j=len(vs);vs.extend([tuple(x) for x in P]);fs.append(tuple(range(j,j+4)))
def face_point(face,u,y,norm=None):
 if face=='east':return W(e1 if norm is None else norm,u,y)
 if face=='north':return W(u,n1 if norm is None else norm,y)
 if face=='south':return W(u,n0 if norm is None else norm,y)
 return W(e0 if norm is None else norm,u,y)
def wall_quad(face,label,mat,a,b,ylo,yhi,norm=None):
 if b-a<.0001 or yhi-ylo<.0001:return
 P=[face_point(face,a,ylo,norm),face_point(face,b,ylo,norm),face_point(face,b,yhi,norm),face_point(face,a,yhi,norm)]
 if face in ('north','west'):P.reverse()
 quad(label,mat,P)
def opening(face,i,a,b,ylo,yhi,outer,inner,frame_count=2):
 label=face+' opening '+str(i);mat=glasses[face]
 wall_quad(face,label+' glazing',mat,a,b,ylo,yhi,inner)
 # Solid stone returns, attached to both sides of the opening.
 for u in [a,b]:quad(label+' jamb',stones[face],[face_point(face,u,ylo,outer),face_point(face,u,yhi,outer),face_point(face,u,yhi,inner),face_point(face,u,ylo,inner)])
 for y in [ylo,yhi]:quad(label+' sill or head',stones[face],[face_point(face,a,y,outer),face_point(face,b,y,outer),face_point(face,b,y,inner),face_point(face,a,y,inner)])
 # Small real strip divisions: physical frames, inferred thickness.
 sign=1 if face in ('east','north') else -1;pos=inner+sign*.035
 for k in range(1,frame_count+1):
  y=ylo+(yhi-ylo)*k/(frame_count+1);wall_quad(face,label+' horizontal transom',frame,a,b,y-.055,y+.055,pos)
 # Slim vertical mullion, not a flat fake window sticker.
 c=(a+b)*.5;wall_quad(face,label+' center mullion',frame,c-.045,c+.045,ylo,yhi,pos)
for i,(a,z,yb,yt) in enumerate(eastwin):opening('east',i,a,z,yb,yt,e1+.09,0.,2)
# Actual north side strips; width remains apparent calibration estimate. Fit
# plane 18.83 m is inside outer corner n=19.88, giving real relief.
northwin=[(v-.78,v+.78,wn['bottomY'],wn['topY']) for v in wn['windowEOffsetsM']]
# South only measured nearest strip; hidden ones do not get invented windows.
southwin=[(ws['stripEOffsetM']-.85,ws['stripEOffsetM']+.85,ws['bottomY'],ws['topY'])]
for face,wins,outer,inner in [('north',northwin,n1,wn['normalAlongN_M']),('south',southwin,n0,max(n0+.55,ws['stripAlongN_M']-1.0))]:
 us=sorted(set([e0,e1]+[v for a in wins for v in a[:2]]));ys=sorted(set([y0,y1]+[v for a in wins for v in a[2:]]))
 for a,z in zip(us[:-1],us[1:]):
  for yb,yt in zip(ys[:-1],ys[1:]):
   u=(a+z)*.5;y=(yb+yt)*.5
   if any(l<u<h and l0<y<h0 for l,h,l0,h0 in wins):continue
   wall_quad(face,face+' measured body masonry',stones[face],a,z,yb,yt,outer)
 for i,(a,z,yb,yt) in enumerate(wins):opening(face,i,a,z,yb,yt,outer,inner,2)
wall_quad('west','inferred reconstructed rear wall',stones['west'],n0,n1,y0,y1,e0)
# Closed roof/base surfaces, not photogrammetric claims.
for y,label in [(y0,'base closure'),(y1,'roof closure')]:
 quad(label,roof,[W(e0,n0,y),W(e1,n0,y),W(e1,n1,y),W(e0,n1,y)])
# Physical wraparound cornices as bounded masonry strips; real height levels
# are fitted, depth/thickness modeled. More pronounced than blurry flat wall.
def ring(label,y,h,w):
 for face,a,z,outer in [('east',n0-w,n1+w,e1+w),('north',e0-w,e1+w,n1+w),('south',e0-w,e1+w,n0-w),('west',n0-w,n1+w,e0-w)]:
  wall_quad(face,label,trim,a,z,y-h/2,y+h/2,outer)
 for Y in (y-h/2,y+h/2):
  # perimeter strip faces, no solid internal duplicate wall
  quad(label+' top edges',trim,[W(e0-w,n0-w,Y),W(e1+w,n0-w,Y),W(e1+w,n0,Y),W(e0-w,n0,Y)])
  quad(label+' top edges',trim,[W(e0-w,n1,Y),W(e1+w,n1,Y),W(e1+w,n1+w,Y),W(e0-w,n1+w,Y)])
  quad(label+' top edges',trim,[W(e0-w,n0,Y),W(e0,n0,Y),W(e0,n1,Y),W(e0-w,n1,Y)])
  quad(label+' top edges',trim,[W(e1,n0,Y),W(e1+w,n0,Y),W(e1+w,n1,Y),W(e1,n1,Y)])
ring('lower actual cornice',b['heightRangeM'][0]-.18,.34,.30)
ring('upper actual cornice',b['heightRangeM'][1]+.24,.43,.36)
ring('upper modeled narrow trim',b['heightRangeM'][1]+.62,.14,.48)
ring('upper roof rim',36.25,.24,.23)
# Existing actual door arches/entrance and measured upper tower stay. The
# earlier ground access objects are not translated or removed by this trial.
for (label,matname),vs in V.items():
 me=bpy.data.meshes.new('679 '+label);me.from_pydata(vs,[],F[(label,matname)]);me.update();ob=bpy.data.objects.new('landmark 178407318 part 679 '+label,me);bpy.context.collection.objects.link(ob);me.materials.append(bpy.data.materials[matname]);ob.pass_index=6001
rep={'eastBodyWidthM':float(n1-n0),'bodyDepthM':float(e1-e0),'eastOpenings':len(eastwin),'northOpenings':len(northwin),'southObservedOpenings':len(southwin),'eastGlassRecessM':float(e1+.09),'northGlassRecessM':float(n1-wn['normalAlongN_M']),'oldGenericHidden':old.name,'eastRemap':reports,'newMeshBatches':len(V),'newFaces':sum(map(len,F.values())),'limits':'Real measured front width/side axes and native texture; modeled cornice thickness, south/back inferred extents, physical recess from fitted plane offset approximate. Upper tower/door elements retained; evaluate actual whole-photo and day/night translated views.'}
(s/'body-679-report-public.json').write_text(json.dumps(rep,indent=2));print('679',rep,flush=True)
if '--save679' in __import__('sys').argv:bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-679-customs-body-candidate.blend'))
