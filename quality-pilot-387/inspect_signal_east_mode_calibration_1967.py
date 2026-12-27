"""Decode previously calibrated day/night anchor camera constants from the
existing shader group, and compare corrected physical surfaces against actual
packed mode photographs. No old depth gate is assumed valid for new geometry."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
O=Path('journey-expansion-1493/signal-east-multiview-1958')
gold=json.load(open(O/'east-gold-cylinder-fit-public.json'));cx,cz=gold['worldCenterXZ'];R=gold['radiusMeters'];lo,hi=gold['estimatedVisibleFacadeHeightRange'];th=np.linspace(0,2*np.pi,160)
G=np.concatenate([np.c_[cx+R*np.cos(th),np.full(len(th),y),cz+R*np.sin(th)] for y in [lo,hi]])
P=np.load(O/'east-selected-green-high53-private.npz')['position'];allcam={}
for mode in ['day','night']:
 d=json.load(open(O/f'east-{mode}-source-projection-graph-private.json'));cams=[];folder=O/f'mode-{mode}-sources-private'
 for group,nodes in d['nodes'].items():
  if ' anchor 'not in group:continue
  node={n['name']:n for n in nodes};origin=np.array(node['Vector Math']['inputs'][1]['value']);axes=np.array([node[f'Vector Math.00{k}']['inputs'][1]['value']for k in [1,2,3]])
  fx=node['Math.001']['inputs'][1]['value'];fy=node['Math.004']['inputs'][1]['value'];color=node['Image Texture']['image'];depth=node['Image Texture.001']['image'];im=cv2.imread(str(folder/d['images'][color]['filename']),cv2.IMREAD_UNCHANGED);h,w=im.shape[:2]
  def project(x):
   x=x[:,[0,2,1]].copy();x[:,1]*=-1;q=(x-origin)@axes.T;z=q[:,2];p=q[:,:2]/z[:,None]*[fx*w,fy*h]+[w*.5-.5,h*.5-.5]
   return p,z
  data={'group':group,'sourceColor':d['images'][color]['filename'],'sourceDepth':d['images'][depth]['filename'],'originBlender':origin.tolist(),'axesBlender':axes.tolist(),'focalNormalized':[fx,fy],'imageDimensions':[w,h]}
  for name,X in [('gold',G),('green-high',P)]:
   pix,z=project(X);ok=(pix[:,0]>=0)&(pix[:,0]<w)&(pix[:,1]>=0)&(pix[:,1]<h)&(z>0);cl=np.rint(pix[ok]).astype(int);cl[:,0]=np.clip(cl[:,0],0,w-1);cl[:,1]=np.clip(cl[:,1],0,h-1)
   data[name]={'inImageFraction':float(ok.mean()),'projectedBounds':[np.round(pix.min(0),1).tolist(),np.round(pix.max(0),1).tolist()],'alphaFractionInImage':float((im[cl[:,1],cl[:,0],3]>16).mean())if ok.any() and im.shape[2]==4 else None}
   if ok.any():
    hull=cv2.convexHull(cl.reshape(-1,1,2));cv2.polylines(im,[hull],True,(255,255,0,255)if name=='gold' else(0,255,0,255),max(2,w//500))
  cams.append(data)
  # visual source calibration overlay only, private image
  rgb=cv2.cvtColor(im[:,:,:3],cv2.COLOR_BGR2RGB);v=Image.fromarray(rgb);v.thumbnail((900,520));v.save(O/f'mode-{mode}-{group.split()[-1]}-overlay-private.jpg',quality=88)
 allcam[mode]=cams
 print(mode,[(x['group'].split()[-1],x['gold']['inImageFraction'],x['gold']['alphaFractionInImage'],x['green-high']['inImageFraction'],x['green-high']['alphaFractionInImage'])for x in cams])
(O/'east-mode-source-calibration-private.json').write_text(json.dumps(allcam,indent=2))
