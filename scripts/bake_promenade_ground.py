"""Bake real pavement appearance into static world-space tiles from licensed
2015 promenade stills. No people, railing, vegetation or sky is projected.
The fitted camera horizontal poses are approximate; median eye height assumed
1.68 m over a locally flat ground. This is appearance mapping, not a terrain survey.
All photographic output tiles retain CC BY-SA 4.0.
"""
from pathlib import Path
import argparse,json,hashlib,math
import numpy as np,cv2,pycolmap as c
p=argparse.ArgumentParser();p.add_argument('sfm',type=Path);p.add_argument('originals',type=Path);p.add_argument('alignment',type=Path);p.add_argument('mapData',type=Path);p.add_argument('output',type=Path);p.add_argument('manifest',type=Path);a=p.parse_args()
cv2.setNumThreads(2);a.output.mkdir(parents=True,exist_ok=True)
r=c.Reconstruction(str(a.sfm/'sparse/0'));ims={int(im.name[:3]):im for im in r.images.values()};cal=json.load(open(a.alignment));A=np.array(cal['A']);T=np.array(cal['T']);scale=cal['scale']
geo=json.load(open(a.mapData));rows=np.asarray(geo['rows']);holes=[h['ring'] for h in geo['holes']]
# Human-marked static pavement. Source coordinates refer to 1100x825 views.
masks={
 0:[[(245,647),(658,578),(747,575),(785,621),(1100,630),(1100,825),(57,825),(160,738)]],
 5:[[(0,649),(102,649),(291,725),(504,805),(544,825),(0,825)]],
 6:[[(0,705),(171,696),(285,692),(510,692),(775,703),(839,744),(1100,767),(1100,825),(0,825)]],
 7:[[(0,750),(130,742),(234,758),(438,800),(602,825),(0,825)]],
 10:[[(0,625),(213,633),(342,661),(731,710),(1100,750),(1100,825),(0,825)]],
 11:[[(0,618),(348,620),(535,660),(880,665),(1100,672),(1100,825),(0,825)]],
 13:[[(0,652),(362,644),(551,655),(864,704),(1100,732),(1100,825),(0,825)]]
}
sources=[];tileIds=set();G=32;N=768
for i,rings in masks.items():
 im=ims.get(i)
 if not im:continue
 photo=cv2.imread(str(a.originals/im.name));photo=cv2.resize(photo,(1600,1200),interpolation=cv2.INTER_AREA);h,w=photo.shape[:2];mask=np.zeros((h,w),'uint8')
 for ring in rings:cv2.fillPoly(mask,[np.rint(np.array(ring)*[w/1100,h/825]).astype('int32')],255)
 alpha=cv2.distanceTransform(mask,cv2.DIST_L2,3)
 # Match material albedo target, not raw photographed light level.
 p=photo[mask>0].mean(axis=1);gain=np.clip(137/np.percentile(p,67),.8,1.65);photo=np.clip(photo.astype('float32')*gain,0,255).astype('uint8')
 f,cx,cy,k=im.camera.params;f*=w/im.camera.width;cx*=w/im.camera.width;cy*=w/im.camera.width
 K=np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
 R=im.cam_from_world().rotation.matrix()@A.T;C=im.projection_center()@A.T*scale+T;C[1]=1.68
 sy,sx=np.where(mask[::24,::24]>0);uv=np.stack([sx*24,sy*24],axis=1).astype('float32')
 rays=np.c_[cv2.undistortPoints(uv[:,None],K,np.array([k,0,0,0,0])).reshape(-1,2),np.ones(len(uv))]@R
 t=-C[1]/rays[:,1];valid=(t>0)&(t<=22);P=C+rays[valid]*t[valid,None]
 if not len(P):continue
 lim=(P[:,0].min()-1,P[:,0].max()+1,P[:,2].min()-1,P[:,2].max()+1)
 for ix in range(math.floor(lim[0]/G),math.floor(lim[1]/G)+1):
  for iz in range(math.floor(lim[2]/G),math.floor(lim[3]/G)+1):tileIds.add((ix,iz))
 sources.append(dict(i=i,photo=photo,alpha=alpha,C=C,R=R,K=K,k=k,lim=lim,gain=float(gain)))
tiles=[];sourceArea={}
for ix,iz in sorted(tileIds):
 x0=ix*G;z0=iz*G;dx=G/N
 xx,zz=np.meshgrid(x0+(np.arange(N)+.5)*dx,z0+(np.arange(N)+.5)*dx)
 pts=np.stack([xx,np.zeros_like(xx),zz],-1)
 west=np.interp(zz[:,0],rows[:,0],rows[:,1]);east=np.interp(zz[:,0],rows[:,0],rows[:,2])
 validLand=(xx>west[:,None]+.15)&(xx<east[:,None]-1.55)
 for ring in holes:
  poly=np.rint((np.array(ring)-[x0,z0])*N/G).astype('int32')
  m=np.zeros((N,N),'uint8');cv2.fillPoly(m,[poly],255);validLand&=m==0
 rgb=np.zeros((N,N,3),'float32');den=np.zeros((N,N),'float32');coverage=np.zeros_like(den);used=[]
 for s in sources:
  lx,hx,lz,hz=s['lim']
  if hx<x0 or lx>x0+G or hz<z0 or lz>z0+G:continue
  v=(pts-s['C'])@s['R'].T
  q=v[...,:2]/np.maximum(v[...,2,None],.00001)
  q*=1+s['k']*np.sum(q*q,axis=-1,keepdims=True)
  uv=(q*s['K'][0,0]+[s['K'][0,2],s['K'][1,2]]).astype('float32');dep=np.linalg.norm(pts-s['C'],axis=-1)
  alp=cv2.remap(s['alpha'],uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
  # Smoothly limit distant oblique samples; foreground confidence also
  # shrinks at manually masked boundaries.
  w=np.clip(alp/55,0,1)*np.clip((22-dep)/7,0,1)*(v[...,2]>0)*validLand
  support=w>.25;count=int(support.sum())
  if not count:continue
  used.append({'sourceIndex':s['i'],'areaM2':round(count*dx*dx,2)});sourceArea[s['i']]=sourceArea.get(s['i'],0)+count*dx*dx
  quality=w*(1/(1+(dep/9)**2));color=cv2.remap(s['photo'],uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
  rgb+=color*quality[...,None];den+=quality;coverage=np.maximum(coverage,w.astype('float32'))
 keep=coverage>.05
 if keep.sum()<N*N*.001:continue
 result=np.zeros((N,N,4),'uint8');result[:,:,:3]=np.clip(rgb/np.maximum(den[...,None],1e-6),0,255).astype('uint8');result[:,:,3]=np.uint8(np.clip(coverage,0,1)*255)
 name=f'ground-{ix:+d}-{iz:+d}.webp';file=a.output/name;cv2.imwrite(str(file),result,[cv2.IMWRITE_WEBP_QUALITY,90])
 area=float((coverage>.5).sum()*dx*dx);tiles.append(dict(file=name,x=x0,z=z0,size=G,resolution=N,areaM2=area,sources=used,sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
 print(name,'area',round(area,1),'sources',used,flush=True)
out={'tiles':tiles,'totalAreaM2':sum(t['areaM2'] for t in tiles),'sourceAreasM2':sourceArea,'license':'CC BY-SA 4.0','author':'Soramimi','capture_date':'2015-09-14','warning':'Static ground appearance projected using calibrated orientations, approximate map positions and assumed camera height. Bound to OSM promenade polygon, excludes mapped holes. No current-condition or surveyed-geometric accuracy claim.'}
a.manifest.write_text(json.dumps(out,indent=2)+'\n');print('total',out['totalAreaM2'])
