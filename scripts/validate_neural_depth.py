"""Compare DA3 relative depth to same-source sparse registered COLMAP points.
Fit scalar from 70% of correspondences, report held-out depth consistency.
Not independent surveyed ground truth.
"""
import numpy as np,pycolmap as c,sys,json
from scipy.ndimage import map_coordinates
r=c.Reconstruction(sys.argv[1]);j=np.load(sys.argv[2]);D=j['depth'][0]
scale=json.load(open('data/reconstruction/telegraph-alignment.json'))['scale_m_per_sfm_unit']
for i,im in enumerate(sorted(r.images.values(),key=lambda a:a.name)):
 cam=r.cameras[im.camera_id];pose=im.cam_from_world();px=[];z=[]
 for p in im.points2D:
  if not p.has_point3D():continue
  q=r.points3D[p.point3D_id];pos=pose.rotation.matrix()@q.xyz+pose.translation
  px.append(p.xy/[cam.width,cam.height]*[D.shape[2],D.shape[1]]);z.append(pos[2])
 px=np.array(px);z=np.array(z);dp=map_coordinates(D[i],[px[:,1],px[:,0]],order=1,mode='nearest')
 idx=np.where((dp>0)&np.isfinite(dp)&(z>0))[0];rng=np.random.default_rng(2026+i);rng.shuffle(idx);train,test=np.split(idx,[int(.7*len(idx))])
 ratio=np.median(z[train]/dp[train]);err=(ratio*dp[test]-z[test])*scale
 print(im.name,'observations',len(idx),'median error m',np.median(abs(err)),'90th percentile m',np.percentile(abs(err),90))
