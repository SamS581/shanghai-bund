"""Publish only owner-authorized static-building crops and depth maps.
No raw photos, people, GPS EXIF, or original private media URLs.
The measured blue channel identifies cross-supported depth; local
bounded interpolation is lower confidence and never counted as measured."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('dense',type=Path);p.add_argument('out',type=Path);p.add_argument('report',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(2);meta=json.load(open(a.dense/'metrics.json'));views=json.load(open('data/reconstruction/owner-skyline-refined.json'))['views'];m=json.load(open('data/bund-osm.json'));edges=[]
for b in m['east']:
 ring=np.array(b['ring'])
 for x,y in zip(ring,np.roll(ring,1,axis=0)):edges.extend(np.linspace(x,y,max(2,int(np.linalg.norm(x-y)/2))))
tree=cKDTree(edges)
for i,row in enumerate(meta['views']):
 q=np.load(a.dense/f'dense-{i}.npz');d=q['depth'];valid=q['valid'];mask=q['mask'];h,w=d.shape;top=int(q['top'])
 dist,idx=distance_transform_edt(~valid,return_indices=True);filled=(dist<=8)&mask&~valid
 z=np.where(valid,d,np.where(filled,d[tuple(idx)],0));conf=np.where(valid,255,np.where(filled,np.rint(135*(1-dist/12)),0)).astype(np.uint8)
 packed=np.rint(z*10).astype(np.uint16);rgb=np.stack((packed>>8,packed&255,conf),-1).astype(np.uint8)
 Image.fromarray(rgb).save(a.out/f'view-{i}-depth.webp',lossless=True,method=6)
 # 1280×960 undistorted prepared image, only the selected static crop
 # is retained; alpha marks observed or bounded-fill image pixels.
 f=views[i]['focalPixels']*1.6;K=np.array([[f,0,640],[0,f,480],[0,0,1.]])
 maps=cv2.initUndistortRectifyMap(K,np.array([views[i]['radial'],0,0,0,0]),None,K,(1280,960),cv2.CV_32FC1)
 fn=next((a.prepared/'images').rglob(row['name']+'.jpg'));im=cv2.resize(cv2.imread(str(fn)),(1280,960),interpolation=cv2.INTER_AREA);im=cv2.remap(im,*maps,cv2.INTER_LINEAR)[top*2:(top+h)*2]
 alpha=cv2.resize((valid|filled).astype(np.uint8)*255,(w*2,h*2),interpolation=cv2.INTER_NEAREST)
 col=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);col[alpha==0]=0
 Image.fromarray(np.dstack((col,alpha))).save(a.out/f'view-{i}-color.webp',quality=92,method=6)
 xyz=q['world'][valid];row.update({'mapEdgeMedianM':float(np.median(tree.query(xyz[:,[0,2]])[0])),'boundedInferredPixels':int(filled.sum()),'crop':[0,top,w,top+h],'grid':[w,h],'K':q['K'].tolist(),'worldToCamera':q['R'].tolist(),'cameraLocalM':q['C'].tolist()})
 print(i,row['mapEdgeMedianM'],row['boundedInferredPixels'])
meta['packing']='Depth RG in decimeters; B=255 measured, 1..134 bounded interpolation, 0 unsupported. Static texture alpha, prepared camera crop only. Owner-authorized media.'
a.report.write_text(json.dumps(meta,indent=2)+'\n')
