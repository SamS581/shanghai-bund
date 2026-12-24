"""Visible tower apex anchors from eight TRAINING perspective images.
Estimate one shared geographic rotation per capture sequence; validate by
leave-one-training-photo-out. Whole-photo evaluation photos are never read.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from argparse import ArgumentParser
# Pixel coordinates at 768x576. Three recognizable apexes in order:
# Oriental Pearl antenna, SWFC upper edge midpoint, Shanghai Tower roof.
MARKS={
 'day':{
 '1420655462271282':[[351,154],[524,207],[557,158]],
 '1239128657817516':[[201,128],[385,203],[411,161]],
 '1188831352453799':[[134,120],[337,209],[364,169]],
 '1046842177306845':[[319,171],[487,216],[515,169]]},
 'night':{
 '1373530047717994':[[461,199],[684,221],[726,161]],
 '1548026176123716':[[385,219],[560,254],[591,213]],
 '2010747576170890':[[351,189],[520,233],[551,192]],
 '1148059940373520':[[359,230],[528,263],[556,224]]}}
def unit(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
def main():
 p=ArgumentParser();p.add_argument('lighting',type=Path);p.add_argument('osm',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 osm=json.load(open(a.osm));xyz=[]
 for id in ['40778038','10691100','165792123']:
  b=next(b for b in osm['east'] if b['id']==id);x,z=(817.2718,-218.8545) if id=='40778038' else np.array(b['ring']).mean(axis=0);xyz.append([x,b['height'],z])
 P=np.array(xyz);results={}
 for mode,marks in MARKS.items():
  root=a.lighting/mode;m=json.load(open(root/'manifest.json'));rows={v['photoId']:v for v in m['views'] if v['role']=='train'};assert set(marks)<=set(rows);f=float(np.loadtxt(root/'train/sparse/0/cameras.txt',dtype=str,ndmin=2)[0][4])*.5
  C=np.array([rows[id]['cameraWorldM'] for id in marks]);R=np.array([Rotation.from_quat(np.array(rows[id]['quatWXYZ'])[[1,2,3,0]]).as_matrix() for id in marks]);UV=np.array(list(marks.values()),np.float32);D=unit(P[None]-C[:,None])
  def rays(scale):return unit(np.dstack([(UV[...,0]-383.5)/(f*scale),(UV[...,1]-287.5)/(f*scale),np.ones(UV.shape[:2])]))
  def calc(p,ids):
   mat=Rotation.from_rotvec(p[:3]).as_matrix();q=D[ids]@mat.T;q=np.einsum('nij,nkj->nki',R[ids],q);return unit(q),rays(p[3])[ids]
  def err(p,ids):
   A,B=calc(p,ids);return (A-B).ravel()
  def deg(p,ids):
   A,B=calc(p,ids);return np.degrees(np.arccos(np.clip((A*B).sum(-1),-1,1)))
  n=len(C);allidx=np.arange(n);prior=np.array([0.,0.,0.,1.]);fit=least_squares(err,prior,args=(allidx,),bounds=([-np.pi,-np.pi,-np.pi,.8],[np.pi,np.pi,np.pi,1.2]),loss='soft_l1',f_scale=.012).x;hold=[]
  for i in allidx:
   train=allidx[allidx!=i];f0=least_squares(err,prior,args=(train,),bounds=([-np.pi,-np.pi,-np.pi,.8],[np.pi,np.pi,np.pi,1.2]),loss='soft_l1',f_scale=.012).x
   hold.append({'photoId':list(marks)[i],'beforeDegrees':deg(prior,[i])[0].tolist(),'afterDegrees':deg(f0,[i])[0].tolist(),'fitFocalScale':float(f0[3])})
  b=np.array([q['beforeDegrees'] for q in hold]);v=np.array([q['afterDegrees'] for q in hold]);priorMed=float(np.median(b));postMed=float(np.median(v));mat=Rotation.from_rotvec(fit[:3]).as_matrix();rep={'trainingPhotoIds':list(marks),'approximateWorldLandmarkXYZ':P.tolist(),'marks768x576':marks,'priorMedianDeg':priorMed,'leaveOneTrainingPhotoOutMedianDeg':postMed,'maxAfterDegrees':float(v.max()),'fitFocalScale':float(fit[3]),'worldCorrection':mat.tolist(),'angleDeg':float(np.degrees(np.linalg.norm(fit[:3]))),'perPhoto':hold,'acceptedApproximate':bool(postMed<priorMed*.3 and postMed<3 and v.max()<6)}
  print(mode,json.dumps(rep),flush=True);results[mode]=rep
 a.out.write_text(json.dumps({'results':results,'limits':'Nominal OSM landmark positions/heights and manually marked training apexes; estimated global rotation and focal scale, not survey accuracy. No whole-photo evaluation data used. Keep original poses for independent relative-field reconstruction; candidate cross-time georeferencing only.'},indent=2))
if __name__=='__main__':main()
