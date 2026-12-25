"""Prepare the complete independently withheld northern stair photograph
with fixed geometry-based evaluation ROI. No reference pixels used to fit
819; crop and semantic static mask are used solely for evaluation."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json
from scipy.ndimage import map_coordinates,binary_erosion
p=Path('quality-pilot-387');d=p/'north-plaza-820-actual';d.mkdir(exist_ok=True)
q=next(q for q in json.load(open('capture/poses.json'))['poses'] if q['id']=='29712271535075107');assert q['role']=='holdout'
C=np.array(q['cameraLocalM']);target=np.array([-5.,-1.,-207.]);fw=target-C;fw/=np.linalg.norm(fw);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);W=H=640;f=.5/np.tan(np.deg2rad(47));Y,X=np.mgrid[:H,:W];ray=np.stack([(X+.5-W/2)/(W*f),(Y+.5-H/2)/(H*f),np.ones_like(X)],-1);r=ray@R@np.array(q['rotationCameraToWorld']);D=np.linalg.norm(r,axis=-1);u=np.mod(np.arctan2(r[...,0],-r[...,2])/(2*np.pi),1);v=.5-np.arcsin(np.clip(r[...,1]/D,-1,1))/np.pi
im=np.array(Image.open(Path('native-route-holdout')/(q['id']+'.jpg')).convert('RGB'));h,w=im.shape[:2];uv=[np.clip(v*h-.5,0,h-1),(u*w-.5)%w];rgb=np.stack([map_coordinates(im[:,:,i],uv,order=1,mode='wrap') for i in range(3)],-1).astype('u1')
L=np.array(Image.open(Path('capture/holdout')/(q['id']+'-labels.png')));l=L[np.clip((v*L.shape[0]).astype(int),0,L.shape[0]-1),(u*L.shape[1]).astype(int)%L.shape[1]]
T=json.load(open(p/'north-plaza-817/tracks-818-private.json'));P=np.array([q['worldM'] for q in T[:3]]);O=P[0,[0,2]];E=P[-1,[0,2]]-O;E/=np.linalg.norm(E);N=np.array([-E[1],E[0]]);pitch=np.linalg.norm(P[-1,[0,2]]-O)/4;rise=(P[0,1]-P[-1,1])/4;deck=P[0,1]+1.5*rise;bottom=deck-7*rise
def project(a,b,y):
 x,z=O+E*a+N*b;P=np.array([x,y,z]);r=(P-C)@R.T;return(r[:2]/r[2]*f+.5)*W
M=Image.new('L',(W,H));dr=ImageDraw.Draw(M)
poly=[project(x,z,y).tolist() for x,z,y in [(-pitch,-8,deck),(-pitch,7.35,deck),(5*pitch,7.35,bottom),(5*pitch,-8,bottom)]]
dr.polygon([tuple(v) for v in poly],fill=255);mask=binary_erosion((np.asarray(M)>0)&np.isin(l,[0,1,3,4]),iterations=2)
Image.fromarray(rgb).save(d/'holdout-stair-private.png');Image.fromarray(mask.astype('u1')*255).save(d/'stair-roi-private.png')
(d/'case-private.json').write_text(json.dumps({'id':q['id'],'role':'holdout','C':C.tolist(),'R':R.tolist(),'fov':94,'size':W,'ROIPixels':int(mask.sum()),'roiGeometryPolygon':poly},indent=2));print('820 reserved ROI',int(mask.sum()))
