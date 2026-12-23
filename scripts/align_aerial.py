"""Calibrate a seven-second drone passage from Pexels to approximate map controls.
The source is changen chan, aerial-view-of-shanghai-bund-skyline-33765200.
Ground-plane fit, three manual roof/tower axes and six water-edge samples.
Two additional shoreline samples are held out. No survey claim."""
import argparse,json,base64,gzip
from pathlib import Path
import numpy as np,cv2,pycolmap as c
from scipy.optimize import least_squares
p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('map');p.add_argument('out');a=p.parse_args()
r=c.Reconstruction(a.model);im=next(im for im in r.images.values() if im.name=='011.jpg')
P=[];U=[];colors=[]
for pt in im.points2D:
 if pt.has_point3D():P.append(r.points3D[pt.point3D_id].xyz);U.append(pt.xy);colors.append(r.points3D[pt.point3D_id].color)
P,U=np.array(P),np.array(U)
poly=np.array([[90,445],[190,475],[330,690],[410,850],[240,850],[200,700],[135,550]])
mask=np.array([cv2.pointPolygonTest(poly.astype('float32'),tuple(q),False)>=0 for q in U]);X=P[mask]
rng=np.random.default_rng(2026);best=None
for _ in range(2000):
 x,y,z=X[rng.choice(len(X),3,replace=False)];n=np.cross(y-x,z-x)
 if np.linalg.norm(n)<1e-5:continue
 n/=np.linalg.norm(n);off=-n@x;err=abs(X@n+off);count=(err<.12).sum()
 if best is None or count>best[0]:best=(count,n,off)
_,n,off=best;ok=abs(X@n+off)<.12;_,_,V=np.linalg.svd(X[ok]-X[ok].mean(0),full_matrices=False);n=V[-1];off=-n@X[ok].mean(0)
if im.projection_center()@n+off<0:n=-n;off=-off
e=np.cross(n,[0,0,1]);e/=np.linalg.norm(e);f=np.cross(n,e)
Q=np.stack([-P@e,P@f],1)
marks=[('Customs clock',[189.8,290.7],[-62,119.2]),('HSBC dome',[147.8,298.3],[-62,190]),('Bank of China',[557.2,347.1],[-82,-199])]
ids=[np.argmin(np.linalg.norm(U-q,axis=1)) for _,q,_ in marks];q=Q[ids];target=np.array([p for _,_,p in marks])
shorepix=[(65,443),(111,489),(145,535),(174,585),(202,640),(225,713),(240,784),(251,860)]
shore=[]
for pixel in shorepix:
 uv=im.camera.cam_from_img(np.array(pixel,dtype=float));d=im.cam_from_world().rotation.matrix().T@np.array([*uv,1.]);C=im.projection_center();X=C-(C@n+off)/(d@n)*d;shore.append([-X@e,X@f])
shore=np.array(shore);sh=np.array(json.load(open(a.map))['shoreline']);train=[0,1,3,4,6,7];test=[2,5]
def pred(v,q):
 theta,s,tx,tz=v;co,si=np.cos(theta),np.sin(theta);return q@np.array([[co,si],[-si,co]])*s+[tx,tz]
def err(v):
 t=pred(v,q);s=pred(v,shore[train]);return np.r_[(t-target).ravel(),(s[:,0]-np.interp(s[:,1],sh[:,0],sh[:,1]))*2.5]
sol=least_squares(err,[-2.386,5.505,102,-495],loss='soft_l1',f_scale=10,bounds=([-10,.1,-1500,-1500],[10,30,1500,1500]))
theta,scale,tx,tz=sol.x;co,si=np.cos(theta),np.sin(theta);A=np.array([-co*e-si*f,n,-si*e+co*f]);T=np.array([tx,off*scale,tz])
def world(x):return x@A.T*scale+T
assert np.linalg.det(A)>.999
def compressed(v):return base64.b64encode(gzip.compress(v.tobytes(),mtime=0)).decode()
cloud=np.array([pt.xyz for pt in r.points3D.values()]);rgb=np.array([pt.color for pt in r.points3D.values()]);w=world(cloud)
keep=(w[:,0]>-420)&(w[:,0]<200)&(w[:,1]>-15)&(w[:,1]<180)&(w[:,2]>-480)&(w[:,2]<350)
w,rgb=w[keep],rgb[keep];datum=np.array([-100.,0.,-70.]);# decimetre quantization for large extent
views=[]
for cam in sorted(r.images.values(),key=lambda x:x.name):
 R=cam.cam_from_world().rotation.matrix();views.append({'name':cam.name,'camera':world(cam.projection_center()).tolist(),'forward':(A@R[2]).tolist(),'up':(-A@R[1]).tolist()})
shore_world=pred(sol.x,shore);shore_error=shore_world[:,0]-np.interp(shore_world[:,1],sh[:,0],sh[:,1]);anchor_errors=np.linalg.norm(pred(sol.x,q)-target,axis=1)
out={'source':'changen chan / Pexels video 33765200','registered':r.num_reg_images(),'points':r.num_points3D(),'display_points':len(w),'reprojection_px':r.compute_mean_reprojection_error(),'scale':scale,'A':A.tolist(),'T':T.tolist(),'groundCandidates':int(mask.sum()),'groundInliers':int(best[0]),'groundResidualMedianMeters':float(np.median(abs((P[mask][ok]@n+off))*scale)),'marks':[{'name':z[0],'pixel':U[i].tolist(),'targetXZ':z[2],'reconstructedXZ':pr.tolist(),'approximate_error_m':float(er)} for z,i,pr,er in zip(marks,ids,pred(sol.x,q),anchor_errors)],'shorelinePixels':shorepix,'shorelineMappedXZ':shore_world.tolist(),'shorelineHoldoutErrorsM':shore_error[test].tolist(),'shorelineTrainErrorsM':shore_error[train].tolist(),'estimatedCameraHeightM':float(world(im.projection_center())[1]),'estimatedTrackLengthM':float(np.linalg.norm(np.diff(np.array([v['camera'] for v in views]),axis=0),axis=1).sum()),'datum':datum.tolist(),'positionsGzipDM':compressed(np.rint((w-datum)*10).astype('<i2')),'colorsGzipRGB':compressed(rgb.astype('uint8')),'views':views,'warning':'Coarse registration to approximate roof axes and visible shoreline, not independently surveyed. Shoreline holdout is manual same-image digitization.'}
Path(a.out).write_text(json.dumps(out,separators=(',',':'))+'\n')
print({k:v for k,v in out.items() if k not in ['A','T','positionsGzipDM','colorsGzipRGB','views','shorelinePixels','shorelineMappedXZ']},flush=True)
