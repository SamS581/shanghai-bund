"""Prepare private, unobstructed nighttime 3DGS training views from the
owner's registered boat sequence. Multi-camera intrinsics and the single
geographic similarity are preserved. Original holdout colors kept separate.
Manual broad masks exclude water, boats, and most sky; not perfect contours."""
import argparse,json,shutil,warnings
from pathlib import Path
import cv2,numpy as np,torch
from scipy.spatial.transform import Rotation
from PIL import Image
import train_photoreal_adaptive as base
import photoreal_depth_detail as mod
from photoreal_ply import export_ply
# Broad conservative silhouette outlines in scaled 800-long-edge originals.
POLY={
 'IMG_4574':[(215,356),(218,331),(246,315),(303,307),(333,310),(341,310),(345,192),(354,192),(359,312),(374,302),(415,304),(419,288),(427,288),(427,268),(442,268),(443,287),(459,291),(463,235),(476,235),(483,306),(516,304),(532,321),(552,305),(562,318),(570,359),(215,359)],
 'IMG_4575':[(230,365),(233,335),(262,320),(319,312),(347,320),(353,186),(362,186),(366,325),(388,308),(423,310),(428,293),(439,293),(440,272),(453,272),(456,292),(470,297),(474,239),(486,239),(490,309),(529,318),(558,307),(573,321),(583,365)],
 'IMG_4576':[(137,399),(143,356),(177,332),(207,334),(249,324),(290,333),(312,331),(321,151),(331,151),(335,330),(369,313),(392,350),(429,345),(432,294),(448,295),(449,265),(471,265),(472,291),(498,295),(503,216),(518,216),(530,324),(575,315),(608,334),(632,312),(653,343),(655,399)],
 'IMG_4577':[(100,410),(104,360),(145,333),(177,344),(228,322),(259,338),(297,330),(309,131),(319,131),(325,334),(365,314),(394,347),(435,337),(438,293),(455,292),(455,257),(480,257),(481,289),(509,295),(516,201),(531,201),(542,330),(596,315),(641,334),(667,312),(686,345),(688,410)],
 'IMG_4578':[(120,427),(122,397),(146,379),(194,365),(226,371),(241,234),(254,234),(259,380),(290,358),(313,385),(337,344),(354,344),(354,317),(372,317),(374,343),(391,343),(398,274),(409,274),(419,360),(449,354),(480,370),(505,354),(518,425)],
 'IMG_4579':[(121,425),(124,395),(152,377),(197,369),(231,372),(246,234),(258,234),(263,380),(292,358),(316,383),(340,344),(360,344),(360,318),(378,318),(379,341),(397,344),(405,277),(417,277),(427,361),(453,356),(484,370),(507,354),(521,425)],
 'IMG_4580':[(100,444),(104,375),(130,345),(151,374),(172,367),(202,334),(232,351),(250,145),(266,145),(267,354),(292,343),(356,333),(374,374),(424,312),(450,313),(480,306),(485,272),(510,272),(514,336),(542,337),(546,208),(564,208),(579,333),(609,331),(642,349),(671,328),(689,330),(708,361),(727,389),(727,444)],
 'IMG_4581':[(103,443),(106,374),(132,345),(152,373),(174,367),(203,334),(234,351),(251,145),(267,145),(269,354),(293,343),(358,333),(376,374),(425,311),(450,312),(482,306),(488,272),(513,272),(516,336),(544,337),(549,207),(567,207),(581,333),(612,331),(646,349),(675,328),(693,330),(712,361),(730,389),(730,443)],
 'IMG_4582':[(169,402),(171,361),(187,335),(206,350),(238,344),(272,337),(283,189),(292,189),(295,344),(315,328),(356,326),(376,353),(403,311),(430,311),(448,310),(453,280),(473,280),(474,308),(491,316),(498,234),(512,234),(520,329),(551,321),(575,339),(585,323),(603,337),(625,374),(630,402)]
}
def main():
 p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('calibration',type=Path);p.add_argument('far',type=Path);p.add_argument('farManifest',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(1);torch.set_num_threads(4)
 O=np.array(json.load(open(a.farManifest))['worldOriginM']);cal=json.load(open(a.calibration));views=cal['views'];field,_=base.load(a.far,'cpu');D={k:v.detach().numpy() for k,v in field.items()};N=len(D['means']);samples=[];data=[];cameraRows={'train':[],'holdout':[]};imageRows={'train':[],'holdout':[]}
 for role in cameraRows:
  for d in ['images','masks','sparse/0']:(a.out/role/d).mkdir(parents=True,exist_ok=True)
 for i,v in enumerate(views):
  name=v['name'];role=v['role'];im=cv2.imread(str(next((a.prepared/'images').rglob(name+'.jpg'))));H,W=im.shape[:2];S=1536;scale=S/max(W,H);W,H=round(W*scale),round(H*scale);im=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA)
  sx=W/v['width'];sy=H/v['height'];fx=v['focalPixels']*sx;fy=v['focalPixels']*sy;cx=v['cx']*sx;cy=v['cy']*sy;K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]],np.float32);mp=cv2.initUndistortRectifyMap(K,np.array([v['radial'],0,0,0]),None,K,(W,H),cv2.CV_32FC1);im=cv2.remap(im,*mp,cv2.INTER_LINEAR)
  mask=np.zeros((H,W),np.uint8);cv2.fillPoly(mask,[np.rint(np.array(POLY[name])*S/800).astype(np.int32)],255);mask=cv2.remap(mask,*mp,cv2.INTER_NEAREST);mask=cv2.erode(mask,np.ones((3,3),np.uint8))
  # Keep RGB and masks separate to avoid the alpha-only color collapse.
  outname=name+'.jpg';cv2.imwrite(str(a.out/role/'images'/outname),im,[cv2.IMWRITE_JPEG_QUALITY,95]);cv2.imwrite(str(a.out/role/'masks'/(outname+'.png')),mask)
  R=np.array(v['worldToCamera'],np.float32);C=np.array(v['cameraLocalM'])-O;q=Rotation.from_matrix(R).as_quat()[[3,0,1,2]];t=-R@C;V=np.eye(4,dtype=np.float32);V[:3,:3]=R;V[:3,3]=t
  cameraRows[role].append(f'{i+1} PINHOLE {W} {H} {fx} {fy} {cx} {cy}')
  imageRows[role].append(f'{i+1} '+' '.join(map(str,q))+' '+' '.join(map(str,t))+f' {i+1} {outname}\n')
  item={'name':outname,'photoId':name,'role':role,'cameraWorldM':v['cameraLocalM'],'quatWXYZ':q.tolist(),'translation':t.tolist(),'size':[W,H],'K':K.tolist(),'maskPixels':int((mask>0).sum())};data.append(item)
  if role!='train':continue
  A=640;J=np.array([[fx*A/W,0,(cx+.5)*A/W-.5],[0,fy*A/H,(cy+.5)*A/H-.5],[0,0,1.]],np.float32);row=(name,V,J,None,None,{});d,sig,op=mod.raster_depth(D,row,A);pc=D['means']@R.T+t;x,y,z=pc.T;u=x/np.maximum(z,.1)*J[0,0]+J[0,2];v0=y/np.maximum(z,.1)*J[1,1]+J[1,2];ix=np.flatnonzero((z>150)&(z<2400)&(u>3)&(u<A-4)&(v0>3)&(v0<A-4));xx=np.rint(u[ix]).astype(int);yy=np.rint(v0[ix]).astype(int);ix=ix[(op[yy,xx]>.6)&(abs(d[yy,xx]-z[ix])<np.maximum(12,z[ix]*.025))&(sig[yy,xx]<np.maximum(20,z[ix]*.065))]
  rgba=np.dstack([cv2.cvtColor(im,cv2.COLOR_BGR2RGB),mask]).astype(np.float32)/255;rgb=np.full((N,3),np.nan,np.float32);ux=(u[ix]+.5)*W/A-.5;uy=(v0[ix]+.5)*H/A-.5
  for j in range(0,len(ix),20000):
   q0=cv2.remap(rgba,ux[j:j+20000,None].astype(np.float32),uy[j:j+20000,None].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)[:,0];good=q0[:,3]>.99;rgb[ix[j:j+20000][good]]=q0[good,:3]
  samples.append(rgb);print(name,int(np.isfinite(rgb[:,0]).sum()),flush=True)
 for role in cameraRows:
  (a.out/role/'sparse/0/cameras.txt').write_text('\n'.join(cameraRows[role])+'\n');(a.out/role/'sparse/0/images.txt').write_text('\n'.join(imageRows[role])+'\n')
 A=np.stack(samples);n=np.isfinite(A[...,0]).sum(0);col=np.zeros((N,3),np.float32);err=np.ones(N,np.float32)
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  for j in range(0,N,20000):
   s=A[:,j:j+20000];md=np.nanmedian(s,axis=0);col[j:j+len(md)]=md;err[j:j+len(md)]=np.nanmedian(np.mean(abs(s-md[None]),axis=-1),axis=0)
 known=(n>=2)&np.isfinite(col).all(1)&(err<.14);D['sh']=D['sh'].copy();D['sh'][known]=0;D['sh'][known,0]=(col[known]-.5)/.28209479177387814
 np.savez_compressed(a.out/'initial.npz',**D,step=np.array(0));export_ply(a.out/'initial.npz',a.out/'train/sparse/0/points3D.ply');np.save(a.out/'observed-mask.npy',known)
 manifest={'source':'Owner-authorized 2025 night boat imagery; private','worldOriginM':O.tolist(),'views':data,'trainViews':len(samples),'holdoutViews':sum(v['role']=='holdout' for v in data),'initialPoints':N,'ownerObservedColors':int(known.sum()),'limits':'Original relative SfM intrinsics retained, one global Sim3 alignment estimated. Source masks broadly outline static architecture; no water or boat color embedded. Holdout images separately packaged. Warm start old shared skyline geometry with owner training color only.'};(a.out/'manifest.json').write_text(json.dumps(manifest,indent=2));print({k:v for k,v in manifest.items() if k!='views'},flush=True)
if __name__=='__main__':main()
