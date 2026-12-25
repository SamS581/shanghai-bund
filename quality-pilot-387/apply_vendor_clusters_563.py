"""Add two observed temporary vendor clusters, with measured roof fronts and
apex positions. Actual blue menu/base textures, real internal counter and
rear display surfaces. Unseen side/back and red body are repeated inferred
style. Keep these fixtures separate from certified navigation."""
import bpy,json,numpy as np,math
from mathutils import Vector,Matrix
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'vendor-profile-559';groups=json.load(open(d/'measurement-private.json'))['clusters'];templates=json.load(open(p/'vendor-template-560-private.json'))
def world(o):return np.array([list(o.matrix_world@v.co) for v in o.data.vertices])
def B(P):return np.array([P[0],-P[2],P[1]])
old=np.array(templates['observed cart photo menu']['vertices']);oldtop=old[:2].mean(0);td=old[1]-old[0];td[2]=0.;width0=np.linalg.norm(td);t=td/width0;n=np.array([-t[1],t[0],0.]);B0=np.stack([t,n,[0.,0.,1.]],1)
baseOld=np.array(templates['observed cart photo base']['vertices']);height0=oldtop[2]-baseOld[2:,2].mean()
blue=[o for o in bpy.data.objects if o.name.startswith('observed cart ') or o.name=='observed blue vendor display light']
red=[o for o in bpy.data.objects if o.name.startswith(('observed umbrella','photo-guided red cart','red cart upright','umbrella hanging valance','umbrella support rib')) or o.name=='observed red vendor display light']
umb=np.concatenate([world(o) for o in red if o.type=='MESH' and o.name.startswith('observed umbrella cloth panel')]);top=umb[umb[:,2]>umb[:,2].max()-.02].mean(0)
def transform(A,old,new):
 m=Matrix.Identity(4)
 for i in range(3):
  for j in range(3):m[i][j]=float(A[i,j])
 for i in range(3):m[i][3]=float((new-A@old)[i])
 return m
def copy_obj(src,label,M):
 o=src.copy()
 if src.type in ['MESH','LIGHT']:o.data=src.data.copy()
 o.name='561 '+label+' '+src.name;bpy.context.collection.objects.link(o)
 if src.type=='MESH':
  # Matrix assignment decomposes shear into TRS. For world-vertex meshes
  # with remote origins this moves the roof/cabinet several metres.
  # Bake the exact affine map into the new mesh, preserving UVs/materials.
  o.parent=None;o.matrix_world=Matrix.Identity(4);o.data.transform(M@src.matrix_world)
 else:o.matrix_world=M@src.matrix_world
 return o
def texture_mat(src,name,img,emit=False):
 m=src.copy();m.name=name;n=m.node_tree.nodes;t=next(x for x in n if x.type=='TEX_IMAGE');t.image=bpy.data.images.load(str(img));t.image.pack();return m
def plane(name,verts,mat,uv=None):
 me=bpy.data.meshes.new(name);me.from_pydata([tuple(v) for v in verts],[],[(0,1,2,3)]);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o);me.materials.append(mat)
 if uv:
  u=me.uv_layers.new(name='UVMap')
  for i,xy in enumerate(uv):u.data[i].uv=xy
 return o
def material(name,c,metal=0,rough=.5):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Metallic'].default_value=metal;b.inputs['Roughness'].default_value=rough;return m
white=material('561 vendor counter solid',(.62,.58,.49),.1,.44)
report=[]
for q in groups:
 label=q['label'];a={k:B(v) for k,v in q['corners'].items()};nTop=(a['roofR']+a['roofL'])/2;vec=a['roofR']-a['roofL'];vec[2]=0;tt=vec/np.linalg.norm(vec);nn=np.array([-tt[1],tt[0],0.]);B1=np.stack([tt,nn,[0.,0.,1.]],1);h=q['blueVisibleHeightM'];A=B1@np.diag([q['blueFrontWidthM']/width0,.88 if label=='northern' else .78,h/height0])@B0.T
 M=transform(A,oldtop,nTop);objects=[]
 for o in blue:
  if o.name=='observed cart photo menu':continue # no flat scene-facing photo
  k=copy_obj(o,label,M);objects.append(k)
  if o.name=='observed cart photo base':
   k.data.materials[0]=texture_mat(o.data.materials[0],f'561 {label} actual blue base',d/f'{label}-base-native.png')
 # Rear board inside the open cart, actual menu rectified separately.
 # Front and rear frame have physical depth instead of a projected counter photo.
 v=old.copy();v[:,:2]+=n[:2]*.52;v[0:2,2]-=.08;v[2:4,2]+=.22
 rearMat=texture_mat(bpy.data.materials['actual static blue cart illuminated menu'],f'561 {label} actual rear menu',d/f'{label}-rear-menu-native.png')
 panel=plane('561 '+label+' physical illuminated rear board',[M@Vector(j) for j in v],rearMat,[(0,1),(1,1),(1,0),(0,0)]);objects.append(panel)
 # Physical horizontal counter joining front to rear. The front photo base
 # and existing sides/back/wheels remain 3D.
 front=[old[3].copy(),old[2].copy()];rear=[front[1]+n*.64,front[0]+n*.64]
 counter=plane('561 '+label+' physical counter',[M@Vector(j) for j in front+rear],white);objects.append(counter)
 # Reuse physically modeled umbrella group anchored at actual apex. No claim
 # about measured lower red cart; orientation matches adjacent blue cart.
 apex=B(q['umbrellaApex']);R=B1@B0.T;MR=transform(R,top,apex);reds=[copy_obj(o,label,MR) for o in red]
 report.append({'cluster':label,'blueWidthM':q['blueFrontWidthM'],'visibleHeightM':h,'blueObjects':len(objects),'redAndUmbrellaObjects':len(reds),'rearBoardPhysicalDepthM':.52*(.88 if label=='northern' else .78),'lights':sum(o.type=='LIGHT' for o in objects+reds)})
(p/'vendor-clusters-563-scene-report.json').write_text(json.dumps({'clusters':report,'limits':'Two temporary survey-specific clusters, measured blue cart front and apex, inferred rear/side dimensions and red lower body. Blue display rear is a physical plane and separate horizontal counter. No collision certification; actual withheld render required.'},indent=2));print(report,flush=True);bpy.context.scene.render.use_persistent_data=False;bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-563-vendor-corrected.blend'))
