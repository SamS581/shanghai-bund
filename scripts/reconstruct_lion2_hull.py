"""Approximate volumetric visual hull from the recorded HSBC north lion.
Calibrated multi-view silhouettes constrain the observed sides; unseen back
and concavities are inherently inferred. Source: LOVE SHANGHAI CC BY 4.0."""
import sys,json,struct
from pathlib import Path
import numpy as np,cv2,pycolmap as c
from scipy.ndimage import gaussian_filter,distance_transform_edt,label,minimum_filter,binary_opening,binary_closing
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
root=Path(sys.argv[1]); model=c.Reconstruction(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
camera=model.cameras[1];f,cx,cy,k=camera.params
ims={int(Path(im.name).stem):im for im in model.images.values() if im.has_pose}
views=[]
for i in [12,14,16,18,20,22,24,26,28]:
 im=ims[i];mask=cv2.imread(str(root/'lion-masks'/f'{i:03d}-clean.png'),0)>0
 rgb=cv2.cvtColor(cv2.resize(cv2.imread(str(root/'lion-frames'/f'{i:03d}.jpg')),(640,360),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
 p=im.cam_from_world().matrix();sd=distance_transform_edt(mask)-distance_transform_edt(~mask)
 views.append(dict(i=i,R=p[:,:3],t=p[:,3],C=im.projection_center(),mask=mask,sd=sd,rgb=rgb))
def project(X,v):
 q=X@v['R'].T+v['t'];z=q[:,2];xy=q[:,:2]/np.maximum(z[:,None],1e-8);rr=(xy**2).sum(1);uv=(xy*(1+k*rr[:,None])*f+[cx,cy])/2
 return uv,z
# Derive a tight object search region from matched object points; keep only
# foreground depths in front of the stone facade (z~14 in this local frame).
axes=json.load(open(root/'lion-axes.json'));A=np.array(axes['axes']);n=np.array(axes['wall_normal']);off=axes['wall_offset']
p=np.load(root/'lion-points.npz')['object'];p=p[p@n+off>.5]@A.T
lo=np.percentile(p,[.5],axis=0)[0]-[.83,.35,.35];hi=np.percentile(p,[99.5],axis=0)[0]+[.55,.45,.38]
print('bounds',lo,hi,'point count',len(p),flush=True)
step=.055;shape=np.ceil((hi-lo)/step).astype(int)+1
grid=np.stack(np.meshgrid(*[np.linspace(lo[i],hi[i],shape[i]) for i in range(3)],indexing='ij'),-1);X=grid.reshape(-1,3)@A;seen=np.zeros(len(X),np.int16);hits=np.zeros(len(X),np.int16)
for v in views:
 uv,z=project(X,v);q=np.rint(uv).astype(int);vis=(z>0)&(q[:,0]>=0)&(q[:,0]<640)&(q[:,1]>=0)&(q[:,1]<360);ids=np.where(vis)[0]
 seen[ids]+=1;hits[ids]+=v['sd'][q[ids,1],q[ids,0]]>=-2.0
# Discard points outside more than one reliable silhouette. The bounding
# region prevents extrusion into the unobserved wall behind the object.
occ=((hits>=np.maximum(4,seen-1))&(seen>=4)).reshape(tuple(shape))
silhouette_voxels=int(occ.sum())
# High-confidence stereo evidence carves the space in front of the actual
# observed bronze surface. This corrects convex hull bulges where a real
# surface depth is known, without inventing the unseen backside.
free=np.zeros(len(X),bool)
for ref in [20,28]:
 a=np.load(root/f'lion-depth-{ref}.npz');q=X@a['R'].T+a['t'];z=q[:,2];uv=(q@a['K'].T)[:,:2]/np.maximum(z[:,None],1e-8);pix=np.rint(uv).astype(int)
 inside=(z>0)&(pix[:,0]>=0)&(pix[:,0]<640)&(pix[:,1]>=0)&(pix[:,1]<360);ids=np.where(inside)[0];x,y=pix[ids,0],pix[ids,1]
 good=a['ok'][y,x]&(a['confidence'][y,x]>.31)
 free[ids[good]]|=z[ids[good]]<a['depth'][y[good],x[good]]-.075
occ&=~free.reshape(tuple(shape))
depth_carved=int(silhouette_voxels-occ.sum())
occ=binary_opening(occ,structure=np.ones((3,3,3)));occ=binary_closing(occ,structure=np.ones((3,3,3)));labels,n=label(occ);counts=np.bincount(labels.ravel());counts[0]=0;occ=labels==counts.argmax()
print('grid',shape,'occupied',occ.sum(),flush=True)
field=gaussian_filter(np.pad(occ.astype('float32'),1),.75)
spacing=tuple((hi-lo)/(shape-1));verts,faces,normals,_=marching_cubes(field,level=.47,spacing=spacing,allow_degenerate=False);verts+=lo-np.array(spacing)
# The smoothed isosurface can split very thin supports into fragments.
# Retain only the largest connected mesh component.
ii=np.r_[faces[:,0],faces[:,1],faces[:,2]];jj=np.r_[faces[:,1],faces[:,2],faces[:,0]]
graph=coo_matrix((np.ones(len(ii)),(ii,jj)),shape=(len(verts),len(verts))).tocsr()
ncomp,component=connected_components(graph,directed=False);size=np.bincount(component);keep=component==size.argmax()
faces=faces[np.all(keep[faces],1)];remap=np.cumsum(keep)-1;faces=remap[faces];verts=verts[keep];normals=normals[keep]
canonical=verts.copy();canon_normals=normals.copy();verts=verts@A;normals=normals@A
center=verts.mean(0)
if np.median(np.sum((verts-center)*normals,axis=1))<0:normals=-normals;canon_normals=-canon_normals;faces=faces[:,::-1]
# Assign view-aware actual photo colors to visible hull vertices, with a
# z-buffer self-occlusion check; unresolved backside is neutral bronze.
rgb=np.zeros((len(verts),3),float);best=np.zeros(len(verts));observed=np.zeros(len(verts),bool)
for v in views:
 uv,z=project(verts,v);q=np.rint(uv).astype(int);inside=(z>0)&(q[:,0]>=0)&(q[:,0]<640)&(q[:,1]>=0)&(q[:,1]<360);idx=np.where(inside)[0]
 zb=np.full((360,640),np.inf);np.minimum.at(zb,(q[idx,1],q[idx,0]),z[idx]);maskok=v['sd'][q[idx,1],q[idx,0]]>0
 away=v['C']-verts[idx];length=np.linalg.norm(away,axis=1);front=np.sum(normals[idx]*away/length[:,None],axis=1)
 visible=maskok&(z[idx]-zb[q[idx,1],q[idx,0]]<.09)&(front>.07)
 weight=np.maximum(front,0)**2/np.maximum(length,1)**.3;sel=idx[visible&(weight>best[idx])]
 pixels=q[sel];rgb[sel]=v['rgb'][pixels[:,1],pixels[:,0]];best[sel]=weight[visible&(weight>best[idx])];observed[sel]=True
if observed.any():
 # Unobserved side uses a subdued nearest visible bronze color; explicitly
 # not a captured texture. Suppress strong specular highlights.
 nearest=cKDTree(verts[observed]).query(verts[~observed])[1]
 rgb[~observed]=.68*rgb[observed][nearest]+.32*np.array([45,42,36])
rgb=np.uint8(np.clip(rgb,0,255))
# Canonical object dimensions: x longitudinal, y up, z the depth direction.
# No independent statue dimension was found, so use a 2.15 m appearance
# length as an explicit estimate, not a measured size.
raw_extent=np.ptp(canonical,axis=0);uniform=2.15/raw_extent[0]
xyz=(canonical-np.array([(.5*(canonical[:,0].min()+canonical[:,0].max())),canonical[:,1].min(),.5*(canonical[:,2].min()+canonical[:,2].max())]))*uniform
nor=canon_normals.copy()
# Choose a source photo per visible face using the calibrated projection,
# visibility and surface orientation. A texture atlas preserves actual image
# detail beyond the vertex-color sampling resolution.
faceCenter=verts[faces].mean(1);faceN=normals[faces].mean(1);faceN/=np.maximum(np.linalg.norm(faceN,axis=1)[:,None],1e-8)
faceView=np.full(len(faces),-1,np.int16);faceBest=np.zeros(len(faces));uvs=[]
for vi,v in enumerate(views):
 uv,z=project(verts,v);uvs.append(uv);q=np.rint(uv).astype(int)
 good=(z>0)&(q[:,0]>=0)&(q[:,0]<640)&(q[:,1]>=0)&(q[:,1]<360);ids=np.where(good)[0]
 visible=np.zeros(len(verts),bool);zb=np.full((360,640),np.inf);np.minimum.at(zb,(q[ids,1],q[ids,0]),z[ids]);zb=minimum_filter(zb,size=3)
 visible[ids]=(v['sd'][q[ids,1],q[ids,0]]>=.5)&(z[ids]-zb[q[ids,1],q[ids,0]]<.11)
 delta=v['C']-faceCenter;norm=np.linalg.norm(delta,axis=1);front=np.sum(faceN*delta/norm[:,None],axis=1)
 weight=np.maximum(front,0)**2/np.maximum(norm,1)**.2
 select=np.all(visible[faces],axis=1)&(front>.10)&(weight>faceBest)
 faceView[select]=vi;faceBest[select]=weight[select]
print('textured faces',int((faceView>=0).sum()),'of',len(faces),flush=True)
# Build compact 3x3 atlas from cropped, masked high-resolution source pixels.
tileW,tileH=960,540;atlas=np.zeros((tileH*3,tileW*3,3),np.uint8)
for vi,v in enumerate(views):
 tile=cv2.resize(cv2.imread(str(root/'lion-frames'/f"{v['i']:03d}.jpg")),(tileW,tileH),interpolation=cv2.INTER_AREA)
 alpha=cv2.resize(v['mask'].astype('uint8'),(tileW,tileH),interpolation=cv2.INTER_NEAREST)>0
 tile[~alpha]=0;row,col=divmod(vi,3);atlas[row*tileH:(row+1)*tileH,col*tileW:(col+1)*tileW]=tile
ok,jpeg=cv2.imencode('.jpg',atlas,[cv2.IMWRITE_JPEG_QUALITY,91])
# Keep original vertex normals & fallback colors and share atlas vertices
# by original vertex plus selected camera, rather than duplicating all faces.
pos=xyz.astype('<f4');nor=nor.astype('<f4');srgb=rgb.astype(float)/255;lin=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4);color=np.c_[np.uint8(lin*255+.5),np.full(len(rgb),255)].astype('uint8')
fallback=faces[faceView<0].astype('<u4').ravel();atlasPos=[];atlasNor=[];atlasUV=[];atlasIX=[];keys={}
for fi in np.where(faceView>=0)[0]:
 vi=int(faceView[fi]);row,col=divmod(vi,3)
 for old in faces[fi]:
  key=(int(old),vi);ii=keys.get(key)
  if ii is None:
   ii=len(atlasPos);keys[key]=ii;atlasPos.append(pos[old]);atlasNor.append(nor[old]);u,v=uvs[vi][old];atlasUV.append([(col+u/640)/3,(row+v/360)/3])
  atlasIX.append(ii)
ap=np.asarray(atlasPos,dtype='<f4');an=np.asarray(atlasNor,dtype='<f4');au=np.asarray(atlasUV,dtype='<f4');ai=np.asarray(atlasIX,dtype='<u4')
blobs=[pos.tobytes(),nor.tobytes(),color.tobytes(),fallback.tobytes(),ap.tobytes(),an.tobytes(),au.tobytes(),ai.tobytes(),jpeg.tobytes()]
offsets=[];chunk=b''
for b in blobs:offsets.append(len(chunk));chunk+=b+b'\0'*(-len(b)%4)
viewsGL=[{'buffer':0,'byteOffset':o,'byteLength':len(b),**({'target':34963 if i in [3,7] else 34962} if i<8 else {})} for i,(o,b) in enumerate(zip(offsets,blobs))]
access=[{'bufferView':0,'componentType':5126,'count':len(pos),'type':'VEC3','min':pos.min(0).tolist(),'max':pos.max(0).tolist()},{'bufferView':1,'componentType':5126,'count':len(pos),'type':'VEC3'},{'bufferView':2,'componentType':5121,'normalized':True,'count':len(pos),'type':'VEC4'},{'bufferView':3,'componentType':5125,'count':len(fallback),'type':'SCALAR'},{'bufferView':4,'componentType':5126,'count':len(ap),'type':'VEC3','min':ap.min(0).tolist(),'max':ap.max(0).tolist()},{'bufferView':5,'componentType':5126,'count':len(an),'type':'VEC3'},{'bufferView':6,'componentType':5126,'count':len(au),'type':'VEC2'},{'bufferView':7,'componentType':5125,'count':len(ai),'type':'SCALAR'}]
gltf={'asset':{'version':'2.0','generator':'Bund calibrated silhouette and stereo reconstruction'},'buffers':[{'byteLength':len(chunk)}],'bufferViews':viewsGL,'accessors':access,'images':[{'bufferView':8,'mimeType':'image/jpeg'}],'textures':[{'source':0,'sampler':0}],'samplers':[{'magFilter':9729,'minFilter':9987,'wrapS':33071,'wrapT':33071}],'meshes':[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1,'COLOR_0':2},'indices':3,'material':0},{'attributes':{'POSITION':4,'NORMAL':5,'TEXCOORD_0':6},'indices':7,'material':1}]}],'materials':[{'pbrMetallicRoughness':{'baseColorFactor':[1,1,1,1],'metallicFactor':.35,'roughnessFactor':.65},'doubleSided':True},{'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':.35,'roughnessFactor':.65},'doubleSided':True}],'nodes':[{'mesh':0}],'scenes':[{'nodes':[0]}],'scene':0}
j=json.dumps(gltf,separators=(',',':')).encode();j+=b' '*(-len(j)%4);glb=struct.pack('<III',0x46546c67,2,12+8+len(j)+8+len(chunk))+struct.pack('<II',len(j),0x4e4f534a)+j+struct.pack('<II',len(chunk),0x004e4942)+chunk
(out/'hsbc-lion.glb').write_bytes(glb)
meta={'registered':model.num_reg_images(),'points':model.num_points3D(),'reprojectionPx':model.compute_mean_reprojection_error(),'mask_views':[v['i'] for v in views],'silhouette_voxels':silhouette_voxels,'depth_carved_voxels':depth_carved,'stereo':json.load(open(root/'lion-depth-stats.json')),'hull_vertices':len(verts),'hull_triangles':len(faces),'estimated_dimensions_m':np.ptp(xyz,axis=0).tolist(),'observed_vertex_fraction':float(observed.mean()),'photo_textured_face_fraction':float((faceView>=0).mean()),'texture_atlas_size':[tileW*3,tileH*3],'canonical_bounds':[lo.tolist(),hi.tolist()],'wall_fit':axes,'scale_assumed_length_m':2.15,'limitations':'Visual hull constrained by silhouettes and carved by supported calibrated stereo depths, not full surface scan. Back and concavities not measured; scale assumed. Actual source photo colors where visible.'}
(out/'hsbc-lion.json').write_text(json.dumps(meta,indent=2))
np.savez_compressed(root/'lion-hull.npz',vertices=xyz,faces=faces,colors=rgb,normals=nor,observed=observed)
print(meta,flush=True)
