"""Recover dark paving stripe locations along the measured connected parapet, training images only.
Sample rays on a broad graded pavement candidate, never copy mottled photo pixels into the material.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates,gaussian_filter,gaussian_filter1d
from scipy.signal import find_peaks
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-connected-parapet-1783';A=J/'signal-south-parapet-views-1769';B=J/'signal-south-parapet-next-1773';W=J/'signal-south-roadside-wide-1762';D=J/'signal-middle-parapet-1780'
fit=json.load(open(D/'joint-middle-wall-public.json'));join=json.load(open(O/'connected-join-private.json'));P=np.array([q['wallTopXYZ'] for q in join if q['status']=='found']);Z0=np.array([q['wallTopXYZ'][2]for q in join if q['status']=='found']);base0=np.array([q['wallBaseY']for q in join if q['status']=='found']);P1=np.array(fit['wallTopXYZ']);Z=np.r_[Z0,P1[-2:,2]];X=np.r_[P[:,0],P1[-2:,0]];Y=np.r_[base0,np.array(fit['wallBaseXYZ'])[-2:,1]]
order=np.argsort(Z);Z,X,Y=Z[order],X[order],Y[order]
# Sample the measured wall path itself and up to 5m into the visible pavement.
z=np.linspace(565,605.929,420);x=np.interp(z,Z,X);y=np.interp(z,Z,Y);u=np.stack([np.gradient(x),np.gradient(z)],-1);u/=np.linalg.norm(u,axis=-1)[:,None];nn=np.stack([u[:,1],-u[:,0]],1);xz=np.stack([x,z],1);across=np.linspace(.5,5.0,48);V=np.empty((len(across),len(z),3));V[:,:,[0,2]]=xz[None,:,:]+across[:,None,None]*nn[None,:,:];V[:,:,1]=y[None,:]-.02*across[:,None]
cams={q['row']:q for q in json.load(open(A/'parapet-camera-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(B/'parapet-camera-public.json'))['views']if q['row']>=81});train=[71,73,74,75,76,77,81,83,84,86];valid=[];colors=[]
for i in train:
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);up=np.cross(r,f);v=V-c;depth=v@f;px=(q['W']-1)/2+q['F']*(v@r)/depth;py=(q['H']-1)/2-q['F']*(v@up)/depth;folder=A if i<81 else B;im=np.asarray(Image.open(folder/f'source{i}-parapet-private.jpg'),float)/255;rgb=np.stack([map_coordinates(im[:,:,k],(py,px),order=1,mode='constant',cval=0)for k in range(3)],-1)
 rr,gg,bb=rgb.transpose(2,0,1);ok=(depth>2)&(depth<30)&(py>560)&(py<q['H']-10)&(px>4)&(px<q['W']-5)&(rgb.max(2)-rgb.min(2)<.18)&(rgb.mean(2)>.15)&(rgb.mean(2)<.85)
 colors.append(rgb);valid.append(ok)
C=np.stack(colors);M=np.stack(valid);withnp=np.where(M[...,None],C,np.nan)
with np.errstate(invalid='ignore'):med=np.nanmedian(withnp,axis=0)
agree=M&(np.nanmean(np.abs(C-med),axis=-1)<.09);support=agree.sum(0)>=2
# Dark relative to a local broad median of the same camera's pavement field.
rgb=np.sum(np.where(agree[...,None],C,0),axis=0)/np.maximum(agree.sum(0)[...,None],1);g=rgb.mean(2);num=gaussian_filter(g*support,(1.5,10));den=gaussian_filter(support.astype(float),(1.5,10));local=num/np.maximum(den,1e-6);dark=np.where(support,np.clip((local-g)/.13,0,1),0)
score=dark.sum(0)/np.maximum(support.sum(0),1);sm=gaussian_filter1d(score,1.1);peaks,_=find_peaks(sm,height=.16,distance=13,prominence=.045)
bands=[]
for k in peaks:
 # Local ridge fit across the first 3 meters, require multiple across rows.
 zz=[];aa=[]
 for j,t in enumerate(across):
  if t>3.5:continue
  sl=slice(max(k-11,0),min(k+12,len(z)));j0=max(k-11,0)+np.argmax(dark[j,sl])
  if support[j,j0] and dark[j,j0]>.28:zz.append(z[j0]);aa.append(t)
 if len(zz)<8:continue
 coef=np.polyfit(aa,zz,1);err=np.abs(np.polyval(coef,aa)-zz);good=err<.48
 if good.sum()<7:continue
 coef=np.polyfit(np.asarray(aa)[good],np.asarray(zz)[good],1)
 if abs(coef[0])>1.6:continue
 center=float(coef[1]);bands.append({'zAtWall':center,'dzPerAcrossM':float(coef[0]),'supportRows':int(good.sum()),'estimatedWidthM':.82})
out={'limits':'Training-only conditional dark stripe ridge positions on candidate graded floor; no source RGB baked into render. Width is visual estimate; all source reserve images excluded. Sparse/ambiguous observations rejected.','trainingRows':train,'candidateBands':bands,'supportSamples':int(support.sum()),'totalSamples':int(support.size)}
(O/'connected-paving-bands-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
pic=np.uint8(np.clip(rgb*255,0,255));pic[~support]=[25,35,45];im=Image.fromarray(pic).resize((1260,144));d=ImageDraw.Draw(im)
for b in bands:
 xx=(b['zAtWall']-z.min())/(z.max()-z.min())*1260;d.line((xx,0,xx+5*b['dzPerAcrossM']/(z.max()-z.min())*1260,144),fill='#58ff7d',width=2)
im.save(O/'connected-paving-bands-private.jpg',quality=95)
