"""Prepare original owner-authorized daylight/evening cameras with fitted
intrinsics, undistorted native crops and predeclared entirely withheld color
image. The original five-view pose calibration already used all five images."""
import argparse,ast,json
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from PIL import Image
def main():
 p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('calibration',type=Path);p.add_argument('maskScript',type=Path);p.add_argument('out',type=Path);a=p.parse_args();polys=excludes=None
 for n in ast.parse(a.maskScript.read_text()).body:
  if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name):
   if n.targets[0].id=='polys':polys=ast.literal_eval(n.value)
   if n.targets[0].id=='excludes':excludes=ast.literal_eval(n.value)
 assert polys and excludes is not None;views=json.load(open(a.calibration))['views'];rows=[]
 for i,v in enumerate(views):
  role='holdout' if v['name']=='IMG_4272' else 'train';base=a.out/role
  for d in ['images','masks']:(base/d).mkdir(parents=True,exist_ok=True)
  im=cv2.imread(str(next((a.prepared/'images').rglob(v['name']+'.jpg'))));W,H=1536,1152;im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA);f=v['focalPixels']*W/800;K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1]],np.float32);mx,my=cv2.initUndistortRectifyMap(K,np.array([v['radial'],0,0,0]),None,K,(W,H),cv2.CV_32FC1);im=cv2.remap(im,mx,my,cv2.INTER_LINEAR)
  mask=np.zeros((H,W),np.uint8);cv2.fillPoly(mask,[np.rint(np.array(polys[i])*[W/800,H/600]).astype(np.int32)],255)
  for x0,y0,x1,y1 in excludes[i]:cv2.rectangle(mask,(round(x0*W/800),round(y0*H/600)),(round(x1*W/800),round(y1*H/600)),0,-1)
  mask=cv2.remap(mask,mx,my,cv2.INTER_NEAREST)
  name='owner-day-'+str(i)+'.jpg';cv2.imwrite(str(base/'images'/name),im,[cv2.IMWRITE_JPEG_QUALITY,96]);cv2.imwrite(str(base/'masks'/(name+'.png')),mask)
  R=np.array(v['worldToCamera']);C=np.array(v['cameraLocalM']);q=Rotation.from_matrix(R).as_quat()[[3,0,1,2]];rows.append({'name':name,'photoId':str(i),'role':role,'cameraWorldM':C.tolist(),'quatWXYZ':q.tolist(),'translation':(-R@C).tolist(),'K':K.tolist(),'size':[W,H],'sourceOrdinal':i})
 (a.out/'manifest.json').write_text(json.dumps({'views':rows,'worldOriginM':[0,0,0],'limits':'Private owner capture; middle photograph excluded from dense stereo and color fit, not original camera calibration.'},indent=2))
 print('Prepared',len(rows),'views',flush=True)
if __name__=='__main__':main()
