"""Fit actual owner-authorized daytime skyline photographs.
EXIF equivalent focal length sets the initial camera; rotation, focal scale
and lens distortion are separately fitted for each frame. Three tower tips
and the Pearl shaft axis calibrate; sphere vertical coordinates are held out. No EXIF or personal media
are copied into the repository by this script.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('metadata',type=Path);p.add_argument('report',type=Path);a=p.parse_args()
rows={Path(r['name']).stem:r for r in json.loads(a.metadata.read_text())}
m=json.loads(Path('data/bund-osm.json').read_text());lat0,lon0=m['origin'];mx=111320*np.cos(np.radians(lat0))
xyz=[]
for id in ['40778038','10691100','165792123']:
 b=next(b for b in m['east'] if b['id']==id);x,z=(817.2718,-218.8545) if id=='40778038' else np.array(b['ring']).mean(axis=0);xyz.append([x,b['height'],z])
xyz.extend([[817.2718,263,-218.8545],[817.2718,90,-218.8545]])
xyz=np.array(xyz)
marks={
'IMG_4244':[[249,116],[483,239],[526,173],[248,231],[247,342]],
'IMG_4236':[[230,128],[479,249],[522,181],[228,240],[225,355]],
'IMG_4272':[[140,147],[447,274],[485,209],[122,258],[108,375]],
'IMG_4278':[[155,152],[497,249],[532,172],[148,262],[139,372]],
'IMG_4281':[[107,147],[466,246],[501,170],[98,259],[86,370]]
}
out=[]
for name,obs in marks.items():
 r=rows[name];obs=np.array(obs);C=np.array([(r['gpsLon']-lon0)*mx,5.25,(lat0-r['gpsLat'])*111125])
 yaw=np.radians(r['gpsDirection']);F=np.array([np.sin(yaw),0,-np.cos(yaw)]);U=np.array([0.,1.,0.]);R=np.cross(F,U);B=np.array([R,-U,F]);f=1000*r['equivalent35MM']/math.hypot(36,24)
 def project(p):
  M=Rotation.from_rotvec(p[:3]).as_matrix()@B;q=(xyz-C)@M.T;xy=q[:,:2]/q[:,2,None];return np.array([400,300])+xy*p[3]*(1+p[4]*np.sum(xy*xy,axis=1)[:,None])
 # Use three tops plus one prior on focal, distortion. Hold out sphere
 # centers so they don't silently bias the fit. Focal prior is weak because
 # the user explicitly noted cropped/wide iPhone lens modes.
 def err(p):return np.r_[(project(p)[:3]-obs[:3]).ravel(),(project(p)[3:,0]-obs[3:,0])*2,(p[3]-f)/10,p[4]*20]
 fit=least_squares(err,[0,-.05,0,f,0],bounds=([-.45,-.45,-.45,f*.72,-.1],[.45,.45,.45,f*1.30,.1]))
 px=project(fit.x);errors=np.linalg.norm(px-obs,axis=1)
 mat=Rotation.from_rotvec(fit.x[:3]).as_matrix()@B
 out.append(dict(name=name,cameraLocalM=C.tolist(),cameraYAssumedM=5.25,worldToCamera=mat.tolist(),width=800,height=600,focalPixels=float(fit.x[3]),radial=float(fit.x[4]),exifEquivalent35MM=r['equivalent35MM'],sourceGPSUsed=True,calibrationPoints=obs[:3].tolist(),heldoutPoints=obs[3:].tolist(),fittedPixels=px.tolist(),fitRMSE=float(np.sqrt(np.mean(errors[:3]**2))),heldoutVerticalRMSE=float(np.sqrt(np.mean((px[3:,1]-obs[3:,1])**2))),sourceSha256=r['sha256']))
 print(name,'C',C.round(1),'f',round(fit.x[3],1),'k',round(fit.x[4],3),'calibration',errors[:3].round(1),'holdout',errors[3:].round(1))
a.report.write_text(json.dumps({'source':'Owner-authorized December 2025 iPhone imagery','coordinateSpace':'map local; position derived from GPS, height assumed','calibrationLimits':'Approximate manual tower tips; holdout sphere centers use nominal heights, not survey. Rotation, focal and radial fitted from 3 tips with focal/distortion priors, shaft x-coordinates constrain rotation; sphere vertical coordinates held out; source location not corrected.','views':out},indent=2)+'\n')
