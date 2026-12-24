"""Georeference the independent lighting reconstruction as a RIGID scene.
Rotate both original scene geometry and camera centers about the same
geographic pivot. Original relative pose geometry and intrinsics stay intact.
Tower marks used only from training photos, with leave-one-photo-out checks.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
def norm(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('lighting',type=Path);p.add_argument('anchorReport',type=Path);p.add_argument('out',type=Path);a=p.parse_args();ar=json.load(open(a.anchorReport))['results'];res={}
 for mode in ['day','night']:
  root=a.lighting/mode;m=json.load(open(root/'manifest.json'));O=np.array(m['worldOriginM']);t=ar[mode];marks=t['marks768x576'];ids=list(marks);P=np.array(t['approximateWorldLandmarkXYZ']);by={v['photoId']:v for v in m['views'] if v['role']=='train'};assert set(ids)<=set(by)
  C=np.array([by[i]['cameraWorldM'] for i in ids]);R=np.array([Rotation.from_quat(np.array(by[i]['quatWXYZ'])[[1,2,3,0]]).as_matrix() for i in ids]);uv=np.array([marks[i] for i in ids]);f=float(np.loadtxt(root/'train/sparse/0/cameras.txt',dtype=str,ndmin=2)[0][4])*.5;obs=norm(np.dstack([(uv[...,0]-383.5)/f,(uv[...,1]-287.5)/f,np.ones(uv.shape[:2])]))
  def pred(p,ix):
   W=Rotation.from_rotvec(p).as_matrix();# Pworld transforms into old local coordinate; original camera local C-O retained
   X=(P-O)@W.T-(C[ix]-O)[:,None];return norm(np.einsum('nij,nkj->nki',R[ix],X))
  def err(p,ix):return (pred(p,ix)-obs[ix]).ravel()
  def angles(p,ix):return np.degrees(np.arccos(np.clip((pred(p,ix)*obs[ix]).sum(-1),-1,1)))
  ix=np.arange(len(ids));prior=np.zeros(3);new=least_squares(err,prior,args=(ix,),loss='soft_l1',f_scale=.012).x;held=[]
  for i in ix:
   f0=least_squares(err,prior,args=(ix[ix!=i],),loss='soft_l1',f_scale=.012).x;held.append({'photoId':ids[i],'priorDegrees':angles(prior,[i])[0].tolist(),'afterDegrees':angles(f0,[i])[0].tolist()})
  W=Rotation.from_rotvec(new).as_matrix();worldFromOld=W.T;allC=np.array([v['cameraWorldM'] for v in m['views']]);transformed=O+(allC-O)@worldFromOld.T;maxshift=float(np.max(np.linalg.norm(transformed-allC,axis=-1)));before=float(np.median([q['priorDegrees'] for q in held]));after=float(np.median([q['afterDegrees'] for q in held]));rep={'lighting':mode,'pivotWorldM':O.tolist(),'worldFromRelativeModel':worldFromOld.tolist(),'angleDeg':float(np.degrees(np.linalg.norm(new))),'priorMedianDegrees':before,'leaveOneTrainingPhotoOutMedianDegrees':after,'maxCameraPositionShiftM':maxshift,'perPhoto':held,'acceptedApproximate':after<before*.3 and after<2,'limits':'Relative field/cameras and original focal lengths preserved. Geographic pivot estimated; actual shifted camera centers not surveyed. Uses nominal skyline landmark coordinates and manual training marks.'};res[mode]=rep;print(mode,json.dumps(rep),flush=True)
 a.out.write_text(json.dumps({'results':res,'limits':'Rigid geographic candidate for the independent local captures, not a surveyed alignment.'},indent=2))
if __name__=='__main__':main()
