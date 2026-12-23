"""Align Soramimi's licensed 2015 photo reconstruction to approximate Bund map.
Use two photographed roof tips as geographic anchors and weak geotag priors.
AIA is a held-out approximate landmark; a mislabeled Bank roof point is rejected.
Camera elevations use a best-fit plane and assumed median height 1.68 m.
"""
from pathlib import Path
import argparse,json,gzip,base64,hashlib,re
import numpy as np,pycolmap as c
from scipy.optimize import least_squares
p=argparse.ArgumentParser();p.add_argument('sfm',type=Path);p.add_argument('metadata',type=Path);p.add_argument('originals',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
r=c.Reconstruction(str(a.sfm/'sparse/0'));ims={int(im.name[:3]):im for im in r.images.values()};meta=json.load(open(a.metadata))
def ray(i,u,v):
 im=ims[i];p=im.camera.cam_from_img(np.array([u,v])*im.camera.width/1100);R=im.cam_from_world().rotation.matrix();d=R.T@np.r_[p,1.];return im.projection_center(),d/np.linalg.norm(d)
def triang(mark):
 A=[];B=[]
 for i,u,v in mark:
  C,d=ray(i,u,v);M=np.eye(3)-d[:,None]*d[None,:];A.append(M);B.append(M@C)
 x=np.linalg.lstsq(np.concatenate(A),np.concatenate(B),rcond=None)[0]
 err=[np.linalg.norm(ims[i].project_point(x)-np.array([u,v])*ims[i].camera.width/1100) for i,u,v in mark]
 return x,np.array(err)
marks=[
 ('Customs upper roof',[(0,540,270),(6,905,185),(11,207,341),(13,414,300)],[-66.2,120.2]),
 ('Peace roof tip',[(9,746,184),(10,202,209),(11,674,181)],[-87,-160]),
 ('AIA south turret (held out)',[(0,739,269),(13,816,217),(11,389,366)],[-72,-43]),
 ('Bank roof point (rejected; inconsistent manual matches)',[(9,1031,92),(10,451,155),(11,927,92)],[-70.5,-212.45])
]
v=list(ims.values());C=np.array([im.projection_center() for im in v]);R=np.array([im.cam_from_world().rotation.matrix() for im in v]);up=-R[:,1,:].mean(0);up/=np.linalg.norm(up)
_,S,V=np.linalg.svd(C-C.mean(0));n=V[-1]*np.sign(V[-1]@up);e=np.cross(n,[0.,0.,1.]);e/=np.linalg.norm(e);f=np.cross(n,e)
def proj(X):return np.stack([-X@e,X@f],axis=-1)
Q=proj(C);P=np.array([triang(mark)[0] for _,mark,_ in marks]);K=proj(P);G=[];source=[]
for im in v:
 i=int(im.name[:3]);m=meta[i];info=m['imageinfo'][0];ex=info['extmetadata'];la=float(ex['GPSLatitude']['value']);lo=float(ex['GPSLongitude']['value']);G.append([(lo-121.48613)*95000,-(la-31.2397)*111000])
 source.append({'index':i,'title':m['title'],'original_url':info['url'],'source_page':info['descriptionurl'],'sha256':hashlib.sha256((a.originals/im.name).read_bytes()).hexdigest(),'gps':[la,lo],'author':'Soramimi','license':'CC BY-SA 4.0'})
G=np.array(G);T=np.array([q for _,_,q in marks])
def pred(p,q):
 angle,s,x,z=p;co=np.cos(angle);si=np.sin(angle);return q@np.array([[co,si],[-si,co]])*s+[x,z]
def err(p):return np.r_[(pred(p,Q)-G).ravel()*.5,(pred(p,K[:2])-T[:2]).ravel()*2]
sol=least_squares(err,[-1.866,37.62,2.098,-191.072],loss='soft_l1',f_scale=12,bounds=([-12,.1,-500,-500],[12,200,500,500]))
angle,scale,tx,tz=sol.x;co,si=np.cos(angle),np.sin(angle)
A=np.array([-co*e-si*f,n,-si*e+co*f]);B=np.array([tx,1.68-np.median(C@n)*scale,tz])
assert np.linalg.det(A)>.9999
def world(x):return np.asarray(x)@A.T*scale+B
def enc(x):return base64.b64encode(gzip.compress(x.tobytes(),mtime=0)).decode()
point=np.array([q.xyz for q in r.points3D.values()]);rgb=np.array([q.color for q in r.points3D.values()]);point=world(point)
keep=(point[:,0]>-500)&(point[:,0]<150)&(point[:,1]>-10)&(point[:,1]<200)&(point[:,2]>-600)&(point[:,2]<600)
point,rgb=point[keep],rgb[keep];datum=np.array([-100.,0.,-100.])
views=[]
for im,g,src in zip(v,G,source):
 R=im.cam_from_world().rotation.matrix();cam=world(im.projection_center());views.append({'name':im.name,'camera':cam.tolist(),'forward':(A@R[2]).tolist(),'up':(-A@R[1]).tolist(),'gpsXZ':g.tolist(),'gpsResidualM':float(np.linalg.norm(cam[[0,2]]-g)),'source':src['source_page']})
anchors=[]
for i,(name,mark,target) in enumerate(marks):
 xyz,px=triang(mark);pos=world(xyz);anchors.append({'name':name,'observations':mark,'targetXZ':target,'position':pos.tolist(),'mapResidualXZ_M':float(np.linalg.norm(pos[[0,2]]-target)),'reprojection_px':px.tolist(),'used':i<2})
res={'source':'Soramimi / Wikimedia Commons, CC BY-SA 4.0; 14 September 2015','sourcePhotos':source,'registered':r.num_reg_images(),'inputCount':10,'points':r.num_points3D(),'displayPoints':int(keep.sum()),'mean_reprojection_px':r.compute_mean_reprojection_error(),'scale':scale,'A':A.tolist(),'T':B.tolist(),'anchorMarks':anchors,'cameraModel':str(next(iter(r.cameras.values())).model),'cameraParams':next(iter(r.cameras.values())).params.tolist(),'sourceWidth':1200,'sourceHeight':900,'gpsMedianResidualM':float(np.median([v['gpsResidualM'] for v in views])),'routeSpanM':float(np.ptp(np.array([v['camera'][2] for v in views]))),'datum':datum.tolist(),'positionsGzipDM':enc(np.rint((point-datum)*10).astype('<i2')),'colorsGzipRGB':enc(rgb.astype('uint8')),'views':views,'warning':'Coarse camera-plane and two-roof anchored alignment, not a survey. Large GPS errors; AIA held out has less reliable pixel correspondences; bank mark rejected. Photographic appearance derivatives retain CC BY-SA 4.0.'}
a.output.write_text(json.dumps(res,separators=(',',':'))+'\n')
print('registered',res['registered'],'points',res['points'],'mean reprojection',res['mean_reprojection_px'],'span',res['routeSpanM'],'GPS median',res['gpsMedianResidualM'],'anchors',[(q['name'],q['mapResidualXZ_M']) for q in anchors])
