"""Calibrate unobstructed owner-authorized night skyline boat views.
Separate camera rotation, focal scale and one radial term per original image.
World locations from GPS and water-relative assumed camera elevation.
The two color-evaluation photos are pose-calibrated only by landmark marks."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from PIL import Image
# Manual marks at landscape 800x600. Three nominal tower tops, then upper
# and lower sphere centers used as independent vertical check.
MARKS={
 'IMG_4574':[[350,200],[435,272],[469,239],[349,255],[350,326]],
 'IMG_4576':[[326,157],[460,269],[510,219],[324,244],[319,350]],
 'IMG_4577':[[314,136],[467,260],[522,204],[312,231],[307,353]],
 'IMG_4580':[[262,138],[496,275],[555,211],[255,254],[245,383]],
 'IMG_4581':[[263,138],[499,275],[558,209],[256,254],[245,383]],
 'IMG_4582':[[288,190],[463,283],[505,236],[282,263],[275,354]],
}
HOLDOUT={'IMG_4576','IMG_4581'}
def main():
 p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('osm',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 m=json.load(open(a.osm));lat0,lon0=m['origin'];mx=111320*np.cos(np.radians(lat0));rows={Path(q['name']).stem:q for q in json.load(open(a.prepared/'private-metadata.json'))};P=[]
 for id in ['40778038','10691100','165792123']:
  b=next(b for b in m['east'] if b['id']==id);x,z=(817.2718,-218.8545) if id=='40778038' else np.array(b['ring']).mean(axis=0);P.append([x,b['height'],z])
 P.extend([[817.2718,263,-218.8545],[817.2718,90,-218.8545]]);P=np.asarray(P);out=[]
 for name,obs in MARKS.items():
  r=rows[name];im=Image.open(a.prepared/'images'/r['relativeImage']);assert abs(im.width/im.height-4/3)<.02;obs=np.array(obs);C=np.array([(r['gpsLon']-lon0)*mx,-1.5,(lat0-r['gpsLat'])*111125])
  yaw=np.deg2rad(r['gpsDirection']);F=np.array([np.sin(yaw),0,-np.cos(yaw)]);U=np.array([0.,1.,0.]);B=np.array([np.cross(F,U),-U,F]);f0=1000*r['equivalent35MM']/math.hypot(36,24)
  def project(q):
   R=Rotation.from_rotvec(q[:3]).as_matrix()@B;d=(P-C)@R.T;xy=d[:,:2]/d[:,2,None];return np.array([400,300])+xy*q[3]*(1+q[4]*np.sum(xy*xy,axis=1)[:,None])
  # The tip of the Pearl antenna is unlit in several night captures:
  # do not interpret the highest illuminated pixel as its physical apex.
  # Fit the two actual skyscraper crowns and the visible upper sphere.
  # The lower sphere's vertical coordinate is held out.
  def residual(q):v=project(q);return np.r_[(v[[1,2,3]]-obs[[1,2,3]]).ravel(),(v[4,0]-obs[4,0])*1.5,(q[3]-f0)/12,q[4]*22]
  fit=least_squares(residual,[0,-.05,0,f0,0],bounds=([-.65,-.65,-.4,f0*.70,-.20],[.65,.65,.4,f0*1.4,.20]),loss='soft_l1',f_scale=3,max_nfev=100);q=fit.x;pred=project(q);error=np.linalg.norm(pred-obs,axis=1);R=Rotation.from_rotvec(q[:3]).as_matrix()@B
  out.append({'name':name,'role':'holdout' if name in HOLDOUT else 'train','cameraLocalM':C.tolist(),'worldToCamera':R.tolist(),'focalPixels800':float(q[3]),'radial':float(q[4]),'fitLandmarkRMSE':float(np.sqrt(np.mean(error[[1,2,3]]**2))),'heldoutLowerSphereVerticalErrorPx':float(abs(pred[4,1]-obs[4,1])),'unlitAntennaTipNotUsed':True,'marks800':obs.tolist(),'fitted800':pred.tolist(),'limits':'Approximate boat camera height and GPS; nominal landmark roof heights; color holdout not used for source sampling.'})
  print(name,round(q[3],1),round(q[4],3),'fit',error[[1,2,3]].round(2),'lower sphere Y',round(pred[4,1]-obs[4,1],2),flush=True)
 a.out.write_text(json.dumps({'views':out,'source':'Owner-authorized unobstructed 2025 evening skyline recordings','limits':'Private camera-by-camera calibration. No photos/EXIF published; height estimated, all landmarks nominal, color holdouts excluded from appearance fit.'},indent=2))
if __name__=='__main__':main()
