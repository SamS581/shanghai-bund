"""Apply accepted training-only global camera corrections to camera metadata;
copy role-specific RGB/masks unchanged. Corrected training clouds must be
reconstructed anew. Whole-photo holdouts remain partitioned."""
import argparse,json,struct,shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
def main():
 p=argparse.ArgumentParser();p.add_argument('lighting',type=Path);p.add_argument('correction',type=Path);p.add_argument('out',type=Path);a=p.parse_args();report=json.load(open(a.correction))['results']
 for mode in ['day','night']:
  correction=report[mode];assert correction['acceptedApproximate'];W=np.array(correction['worldCorrection']);scale=correction['fitFocalScale'];src=a.lighting/mode;dst=a.out/mode;m=json.load(open(src/'manifest.json'));origin=np.array(m['worldOriginM']);cam=np.loadtxt(src/'train/sparse/0/cameras.txt',dtype=str,ndmin=2)[0];width,height=map(int,cam[2:4]);fx,fy,cx,cy=map(float,cam[4:8]);fx*=scale;fy*=scale
  for v in m['views']:
   q=np.array(v['quatWXYZ']);R=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()@W;C=np.array(v['cameraWorldM']);v['previousQuatWXYZ']=v['quatWXYZ'];v['quatWXYZ']=Rotation.from_matrix(R).as_quat()[[3,0,1,2]].tolist();v['translation']=(-R@(C-origin)).tolist();f=R[2];v['heading']=float(np.degrees(np.arctan2(f[0],-f[2]))%360);v['pitch']=float(np.degrees(np.arcsin(f[1])))
  for role in ['train','holdout']:
   folder=dst/role/'sparse/0';folder.mkdir(exist_ok=True,parents=True)
   for kind in ['images','masks']:
    shutil.copytree(src/role/kind,dst/role/kind,dirs_exist_ok=True)
   (folder/'cameras.txt').write_text(f'1 PINHOLE {width} {height} {fx:.10f} {fy:.10f} {cx:.10f} {cy:.10f}\n')
   with open(folder/'cameras.bin','wb') as fp:fp.write(struct.pack('<QiiQQdddd',1,1,1,width,height,fx,fy,cx,cy))
   vv=[v for v in m['views'] if v['role']==role]
   with open(folder/'images.bin','wb') as fp:
    fp.write(struct.pack('<Q',len(vv)))
    for i,v in enumerate(vv):
     fp.write(struct.pack('<i7di',i+1,*v['quatWXYZ'],*v['translation'],1));fp.write(v['name'].encode()+b'\0');fp.write(struct.pack('<Q',0))
  m['geographicCalibration']=correction;m['seedPoints']=0;m['limits']='Training-only tower anchor corrected global rotation and shared focal estimate. Relative positions from provider, absolute geometric uncertainty remains. Original images and frozen roles unchanged; corrected seeds must be recomputed.';(dst/'manifest.json').write_text(json.dumps(m,indent=2))
  print(mode,len(m['views']),correction['leaveOneTrainingPhotoOutMedianDeg'],flush=True)
if __name__=='__main__':main()
