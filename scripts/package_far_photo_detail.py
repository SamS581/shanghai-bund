"""Package measured/learned-depth proxy surfaces and actual training textures
for a streamed, depth-checked photographic detail layer. All RGB inputs are
frozen training-only. Mesh geometry is inferred from the trained field.
"""
import argparse,json,shutil,struct
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('depth',type=Path);p.add_argument('out',type=Path);p.add_argument('--stride',type=int,default=3);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);m=json.load(open(a.dataset/'manifest.json'));origin=np.asarray(m['worldOriginM']);train=[v for v in m['views'] if v['role']=='train'];hold={v['photoId'] for v in m['views'] if v['role']=='holdout'};sources=[]
 for v in train:
  id=v['photoId'];assert id not in hold;path=a.depth/('train-depth-'+id+'.npz')
  if not path.exists():continue
  q=np.load(path);dep=q['depth'].astype(np.float32);sigma=q['sigma'].astype(np.float32);op=q['opacity'].astype(np.float32);H,W=dep.shape;N=m['size'];f=W/2/np.tan(np.deg2rad(m['fovDegrees']/2));cx=W/2-.5;cy=H/2-.5
  photo=a.dataset/'train/images'/v['name'];alpha=np.asarray(Image.open(photo).getchannel('A').resize((W,H),Image.Resampling.BOX),np.float32)/255
  good=(dep>120)&(dep<2048)&(sigma<np.maximum(22,dep*.065))&(op>.70)&(alpha>.99)
  iy=np.arange(0,H,a.stride);ix=np.arange(0,W,a.stride);y,x=np.meshgrid(iy,ix,indexing='ij');d=dep[y,x];valid=good[y,x];R=Rotation.from_quat(np.asarray(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();C=np.asarray(v['cameraWorldM'])-origin
  ray=np.stack([(x-cx)/f,(y-cy)/f,np.ones_like(x)],-1);xyz=((ray*d[...,None])@R+C).astype(np.float32)
  h,w=d.shape;ids=np.arange(h*w).reshape(h,w)
  # Do not bridge depth discontinuities, semantic sky, or missing support.
  faces=[]
  for j in [(ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]),(ids[:-1,1:],ids[1:,:-1],ids[1:,1:])]:
   tri=np.stack(j,-1).reshape(-1,3);z=d.ravel()[tri];ok=valid.ravel()[tri].all(1)&((z.max(1)-z.min(1))<np.maximum(8,z.mean(1)*.035));faces.append(tri[ok])
  face=np.concatenate(faces);used=np.unique(face);lut=np.full(h*w,-1,np.int32);lut[used]=np.arange(len(used));face=lut[face].astype('<u4')
  if len(face)<100:continue
  meshFile='detail-mesh-'+id+'.bin';colorFile='detail-color-'+id+'.png';depthFile='detail-depth-'+id+'.png'
  with (a.out/meshFile).open('wb') as f0:f0.write(struct.pack('<II',len(used),face.size));f0.write(xyz.reshape(-1,3)[used].astype('<f4').tobytes());f0.write(face.tobytes())
  code=np.uint16(np.clip(dep/2048.*65535+.5,0,65535));pack=np.dstack([np.uint8(code>>8),np.uint8(code),np.uint8(np.clip(sigma/128.*255+.5,0,255)),np.uint8(np.clip(op*255+.5,0,255))]);Image.fromarray(pack,'RGBA').save(a.out/depthFile,compress_level=2)
  shutil.copyfile(photo,a.out/colorFile)
  sources.append({'id':id,'meshFile':meshFile,'colorFile':colorFile,'depthFile':depthFile,'cameraWorldM':v['cameraWorldM'],'rotationWorldToCamera':R.tolist(),'translationLocal':(-R@C).tolist(),'intrinsicsNormalized':[f/W,f/H,(cx+.5)/W,(cy+.5)/H],'vertices':len(used),'triangles':len(face),'validDepthPixels':int(good.sum())})
  print(id,len(used),len(face),flush=True)
 assert sources
 report={'source':m['source'],'worldOriginM':origin.tolist(),'sources':sources,'depthEncoding':{'maxM':2048,'sigmaMaxM':128,'alpha':'field opacity','format':'RG depth16 big-endian, B sigma, A opacity'},'limits':'Proxy meshes are learned expected-depth surfaces, not independent measurements. Original training-only image colors; two depth and photo agreement sources are required. No holdout photo in package. Source mesh must be tested at translated views.'}
 (a.out/'far-photo-detail-manifest.json').write_text(json.dumps(report,indent=2));print({'sources':len(sources),'triangles':sum(s['triangles'] for s in sources),'vertices':sum(s['vertices'] for s in sources)},flush=True)
if __name__=='__main__':main()
