"""Training-only rectification of three calibrated images onto the inferred
upper-deck plane. Accept neutral stone pixels only with two-view color agreement.
The rectified color is recorded appearance, not calibrated reflectance; masks
exclude unsampled ground, disagreement and most moving content. Preserve holes.
"""
from pathlib import Path
import numpy as np, cv2, json, warnings
from scipy.ndimage import gaussian_filter, distance_transform_edt
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');Q=np.load(R/'northern-lawn-landward-calibration-private.npz');S=np.load(R/'northern-landward-upper-deck-source-support-private.npz');C,A,K=Q['C'],Q['A'],Q['K'];F,N,B=S['F'],S['N'],S['base'];t0,t1=float(S['tt'][0]),float(S['tt'][-1]);n0,n1=float(S['nn'][0]),float(S['nn'][-1]);sp=.0125;W=int(np.ceil((n1-n0)/sp))+1;H=int(np.ceil((t1-t0)/sp))+1;t,n=np.meshgrid(np.linspace(t0,t1,H),np.linspace(n0,n1,W),indexing='ij');xz=B+t[...,None]*F+n[...,None]*N;g=np.interp(t,S['tt'],S['ground'][:,0]);P=np.stack([xz[...,0],g+.010,xz[...,1]],axis=-1);colors=[];valids=[]
for i in (54,55,56):
 im=cv2.imread(str(R/f'northern-lawn-landward-training{i}-private.jpg'))[...,::-1].astype(np.float32)/255.;h,w=im.shape[:2];l=im@np.array([.2126,.7152,.0722]);y,x=np.indices(l.shape);mask=(y>h*.49)&(y<h*.96)&(im.max(2)-im.min(2)<.15)&(l>.19)&(l<.85);mask=cv2.erode(mask.astype(np.uint8),np.ones((5,5),np.uint8));d=(P-C[i])@A.T;xy=d[...,:2]/np.maximum(d[...,2,None],1e-5)*K[0,0]+K[:2,2];x,y=xy.transpose(2,0,1);good=cv2.remap(mask,x.astype(np.float32),y.astype(np.float32),cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0;good&=d[...,2]>1;rgb=cv2.remap(im,x.astype(np.float32),y.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);colors.append(rgb);valids.append(good)
a=np.array(colors);v=np.array(valids);agree=np.zeros(v.shape,bool)
for i,j in ((0,1),(0,2),(1,2)):
 ok=v[i]&v[j]&(np.max(abs(a[i]-a[j]),axis=2)<.075);agree[i]|=ok;agree[j]|=ok
mask=(agree.sum(0)>=2);sourceOcc=cv2.resize(S['occupancy'].astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)>0;mask&=sourceOcc;mask=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
with warnings.catch_warnings():
 warnings.simplefilter('ignore',RuntimeWarning);color=np.nanmedian(np.where(agree[...,None],a,np.nan),axis=0)
idx=distance_transform_edt(~mask,return_distances=False,return_indices=True);filled=color[idx[0],idx[1]];assert np.isfinite(filled).all()and mask.sum()>100
# Retain a bounded observed high/lower-frequency color layer; not an exact
# albedo. Fill is used only for filtering; actual mask remains zero outside.
median=np.median(filled[mask],axis=0);alpha=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5);alpha=np.clip(alpha/5,0,1);rgba=np.dstack((filled,alpha));cv2.imwrite(str(R/'upper-extension-observed-detail-private.png'),np.uint8(np.clip(rgba[:,:,[2,1,0,3]]*255+.5,0,255)))
# A neutral scalar modulation for all three lights: preserve actual relative
# stone detail but discard capture-specific light and color; missing cells use 1.
l=filled@np.array([.2126,.7152,.0722]);broad=gaussian_filter(l,12);r=np.clip((l/np.maximum(broad,.15))**1.2,.78,1.20);encoded=np.clip(.5+(r-1)*.5,0,1);mod=.5+(encoded-.5)*alpha;cv2.imwrite(str(R/'upper-extension-observed-modulation-private.png'),np.uint8(mod*255+.5));np.savez_compressed(R/'upper-extension-observed-detail-calibration-private.npz',F=F,N=N,base=B,t0=t0,t1=t1,n0=n0,n1=n1,valid=mask)
report={'dimensions':[W,H],'gridSampleM':sp,'trainingViewCount':3,'corroboratedTexels':int(mask.sum()),'threeViewTexels':int((mask&(agree.sum(0)==3)).sum()),'corroboratedAreaApproxM2':float(mask.sum()*(n1-n0)/(W-1)*(t1-t0)/(H-1)),'medianObservedRGB':median.tolist(),'limits':'Recorded colors on inferred measured guard-side plane, not actual surface reflectance. Two-view agreement within .075 display RGB; neutral mask, edge feathering, missing texels not claimed observed. Local holdout excluded. Relative detail only used in physical material trial.'}
print(report,flush=True);(R/'upper-extension-observed-detail-public.json').write_text(json.dumps(report,indent=2))
