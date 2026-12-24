"""Pack locally captured day/night color/proxy geometry, retaining all
source camera calibration and source-specific static masks."""
import argparse,json,struct
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('depth',type=Path);p.add_argument('farManifest',type=Path);p.add_argument('rigid',type=Path);p.add_argument('out',type=Path);p.add_argument('--stride',type=int,default=3);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);origin=np.array(json.load(open(a.farManifest))['worldOriginM']);g=json.load(open(a.rigid))['results']
 for mode in ['day','night']:
  root=a.dataset/mode;meta=json.load(open(root/'manifest.json'));W=np.array(g[mode]['worldFromRelativeModel']);pivot=np.array(g[mode]['pivotWorldM']);camera=np.loadtxt(root/'train/sparse/0/cameras.txt',dtype=str,ndmin=2)[0];fx,fy,cx,cy=map(float,camera[4:8]);sw,sh=map(int,camera[2:4]);sources=[]
  hold={v['photoId'] for v in meta['views'] if v['role']=='holdout'}
  for v in meta['views']:
   if v['role']!='train':continue
   id=v['photoId'];assert id not in hold;path=a.depth/mode/('train-depth-'+id+'.npz')
   if not path.exists():continue
   q=np.load(path);dep=q['depth'].astype(np.float32);sigma=q['sigma'].astype(np.float32);op=q['opacity'].astype(np.float32);h,w=dep.shape
   photo=Image.open(root/'train/images'/v['name']).convert('RGB');maskpath=root/'train/masks'/(v['name']+'.png')
   if not maskpath.exists():maskpath=root/'train/masks'/(Path(v['name']).stem+'.png')
   mask=Image.open(maskpath).convert('L');alpha=np.asarray(mask.resize((w,h),Image.Resampling.BOX),np.float32)/255
   good=(dep>150)&(dep<2048)&(sigma<np.maximum(22,dep*.065))&(op>.70)&(alpha>.99)
   F=fx*w/sw;G=fy*h/sh;X=(cx+.5)*w/sw-.5;Y=(cy+.5)*h/sh-.5
   ys,xs=np.arange(0,h,a.stride),np.arange(0,w,a.stride);y,x=np.meshgrid(ys,xs,indexing='ij');d=dep[y,x];valid=good[y,x]
   R=Rotation.from_quat(np.asarray(v['quatWXYZ'])[[1,2,3,0]]).as_matrix()@W.T;Cworld=pivot+W@(np.array(v['cameraWorldM'])-pivot);C=Cworld-origin
   ray=np.stack([(x-X)/F,(y-Y)/G,np.ones_like(x)],-1);xyz=((ray*d[...,None])@R+C).astype(np.float32)
   hh,ww=d.shape;ids=np.arange(hh*ww).reshape(hh,ww);faces=[]
   for j in [(ids[:-1,:-1],ids[1:,:-1],ids[:-1,1:]),(ids[:-1,1:],ids[1:,:-1],ids[1:,1:])]:
    tri=np.stack(j,-1).reshape(-1,3);z=d.ravel()[tri];ok=valid.ravel()[tri].all(1)&((z.max(1)-z.min(1))<np.maximum(8,z.mean(1)*.035));faces.append(tri[ok])
   face=np.concatenate(faces);used=np.unique(face);lut=np.full(hh*ww,-1,np.int32);lut[used]=np.arange(len(used));face=lut[face].astype('<u4')
   if len(face)<100:continue
   meshFile=mode+'-detail-mesh-'+id+'.bin';colorFile=mode+'-detail-color-'+id+'.webp';depthFile=mode+'-detail-depth-'+id+'.png'
   with (a.out/meshFile).open('wb') as f:f.write(struct.pack('<II',len(used),face.size));f.write(xyz.reshape(-1,3)[used].astype('<f4').tobytes());f.write(face.tobytes())
   code=np.uint16(np.clip(dep/2048.*65535+.5,0,65535));pack=np.dstack([np.uint8(code>>8),np.uint8(code),np.uint8(np.clip(sigma/128.*255+.5,0,255)),np.uint8(np.clip(op*255+.5,0,255))]);Image.fromarray(pack,'RGBA').save(a.out/depthFile,compress_level=2)
   photo.putalpha(mask);photo.save(a.out/colorFile,quality=94,method=3)
   sources.append({'id':id,'meshFile':meshFile,'colorFile':colorFile,'depthFile':depthFile,'cameraWorldM':Cworld.tolist(),'rotationWorldToCamera':R.tolist(),'translationLocal':(-R@C).tolist(),'intrinsicsNormalized':[fx/sw,fy/sh,(cx+.5)/sw,(cy+.5)/sh],'vertices':len(used),'triangles':len(face),'validDepthPixels':int(good.sum())})
  assert len(sources)>=4,(mode,len(sources))
  report={'source':meta['source'],'lighting':mode,'worldOriginM':origin.tolist(),'sources':sources,'directionSensitive':True,'maxSourceDistanceM':100,'depthEncoding':{'maxM':2048,'sigmaMaxM':128,'alpha':'field opacity'},'limits':'Local sweep, not route-wide observed day/night capture. Expected-depth proxy, not independently surveyed. Runtime restricts projection beyond 100 m from sources. No heldout image included.'}
  (a.out/(mode+'-far-photo-detail-manifest.json')).write_text(json.dumps(report,indent=2));print(mode,len(sources),sum(s['triangles'] for s in sources),flush=True)
if __name__=='__main__':main()
