"""Approximate geographic alignment of actual four-view COLMAP points.
This is a diagnostic only; scale comes from mapped frontage width, not survey.
Run from repository root, providing sparse reconstruction and original images.
"""
import sys,json,math
from pathlib import Path
from PIL import Image
import pycolmap as c,numpy as np
r=c.Reconstruction(sys.argv[1]);source=Path(sys.argv[2]);out=Path(sys.argv[3]);out.mkdir(parents=True,exist_ok=True)
ims={im.name:im for im in r.images.values() if im.has_pose}
anchors={'upper_left':[(223,350),(203,336)],'upper_right':[(913,346),(981,336)],
'lower_left':[(204,580),(167,603)],'lower_right':[(936,574),(1007,596)],
'ground_left':[(201,698),(169,731)],'ground_right':[(943,695),(1016,726)]}
def tri(pts):
 A=[];cams=[]
 for name,pt in zip(['01.jpg','02.jpg'],pts):
  im=ims[name];cam=r.cameras[im.camera_id];rel=im.cam_from_world();P=np.c_[rel.rotation.matrix(),rel.translation];uv=np.asarray(pt)*4032/1200;xy=cam.cam_from_img(uv)
  A.extend([xy[0]*P[2]-P[0],xy[1]*P[2]-P[1]]);cams.append((cam,P,uv))
 _,_,V=np.linalg.svd(A);x=V[-1,:3]/V[-1,3]
 return x,[float(np.linalg.norm(cam.img_from_cam(P@np.r_[x,1])-uv)) for cam,P,uv in cams]
p={};errors={}
for k,v in anchors.items():p[k],errors[k]=tri(v)
right=(p['upper_right']-p['upper_left'])+(p['lower_right']-p['lower_left']);right/=np.linalg.norm(right)
# The two-view reconstruction does not have gravity. Derive approximate
# vertical from the convergence of facade vertical lines in two originals.
ups=[]
segments=[('01.jpg',[[(236,350),(204,697)],[(902,346),(943,696)]]),('02.jpg',[[(211,340),(166,727)],[(973,341),(1017,726)]])]
for name,segs in segments:
 im=ims[name];cam=r.cameras[im.camera_id];lines=[]
 for a,b in segs:
  a=np.r_[cam.cam_from_img(np.array(a)*4032/1200),1];b=np.r_[cam.cam_from_img(np.array(b)*4032/1200),1];lines.append(np.cross(a,b))
 v=np.cross(*lines);v*= -1 if v[1]>0 else 1;v/=np.linalg.norm(v)
 ups.append(im.cam_from_world().rotation.matrix().T@v)
up=np.mean(ups,axis=0);up/=np.linalg.norm(up);right-=up*np.dot(right,up);right/=np.linalg.norm(right);normal=np.cross(right,up)
basis=np.stack([right,up,normal],axis=1)
m=json.loads(Path('data/bund-osm.json').read_text());b=next(x for x in m['west'] if x['id']=='178408810')
# Mapped east-facing frontage endpoints, north then south.
a=np.array([-12.15,274.92]);d=np.array([-.03,301.58]);length=np.linalg.norm(d-a)
width=np.mean([np.dot(p['upper_right']-p['upper_left'],right),np.dot(p['lower_right']-p['lower_left'],right)])
scale=float(length/width);origin=(p['ground_left']+p['ground_right'])/2
points=list(r.points3D.values());xyz=np.array([v.xyz for v in points]);col=np.array([v.color for v in points])
local=(xyz-origin)@basis*scale
# Anchor facade depth to robust median of interior points; center horizontally
# between two hand-marked span midpoints. Not a surveyed surface depth.
core=(abs(local[:,0])<13)&(local[:,1]>2)&(local[:,1]<19)
depth_shift=float(np.median(local[core,2]))
xs=[(((p[a]+p[b])/2-origin)@basis*scale)[0] for a,b in [('upper_left','upper_right'),('lower_left','lower_right')]]
x_shift=float(np.mean(xs));local-=np.array([x_shift,0,depth_shift])
# 3D display in existing scene coordinate convention (x east,y up,z south).
worldR=np.array([-(d-a)[0]/length,0,-(d-a)[1]/length]);worldU=np.array([0,1,0]);worldN=np.cross(worldR,worldU);worldBasis=np.stack([worldR,worldU,worldN],axis=1)
center=(a+d)/2;worldCenter=np.array([center[0],0,center[1]])
world=local@worldBasis.T+worldCenter
valid=(abs(local[:,0])<=length/2+.8)&(local[:,1]>=0)&(local[:,1]<=25)&(abs(local[:,2])<=2.0)
data={'source':'Chainwit., Bangkok Bank Building in Shanghai (2024), imgs 01–04, CC BY 4.0','alignment':'Approximate mapped-frontage width and hand-selected photograph anchors; GPS not used in fitting; not surveyed','positions':np.round(world[valid],3).ravel().tolist(),'colors':col[valid].ravel().tolist()}
(out/'telegraph-capture-points.json').write_text(json.dumps(data,separators=(',',':'))+'\n')
# Independent coarse check against reported camera GPS positions.
lat0,lon0=m['origin'];mx=111320*math.cos(math.radians(lat0));mz=111125
def dd(t):return float(t[0])+float(t[1])/60+float(t[2])/3600
cams=[]
for im in ims.values():
 pos=(im.projection_center()-origin)@basis*scale-np.array([x_shift,0,depth_shift]);w=worldBasis@pos+worldCenter
 gps=Image.open(source/im.name).getexif().get_ifd(34853);expected=np.array([(dd(gps[4])-lon0)*mx,(lat0-dd(gps[2]))*mz])
 cams.append(dict(name=im.name,estimated_world=np.round(w,3).tolist(),gps_xz=np.round(expected,3).tolist(),gps_horizontal_difference_m=round(float(np.linalg.norm(w[[0,2]]-expected)),2),gps_reported_accuracy_m=round(float(gps.get(31,0)),2)))
stats=dict(transform={'origin_sfm':origin.tolist(),'basis_sfm':basis.tolist(),'scale':scale,'local_shift':[x_shift,0,depth_shift],'world_basis':worldBasis.tolist(),'world_center':worldCenter.tolist()},input_points=len(points),retained_points=int(valid.sum()),mapped_width_m=float(length),scale_m_per_sfm_unit=scale,anchor_reprojection_error_px=errors,depth_shift_m=depth_shift,local_point_extent_m=np.round(np.percentile(local[valid],[5,50,95],axis=0),3).tolist(),camera_checks=cams)
(out/'telegraph-alignment.json').write_text(json.dumps(stats,indent=2)+'\n')
print(json.dumps(stats,indent=2))
