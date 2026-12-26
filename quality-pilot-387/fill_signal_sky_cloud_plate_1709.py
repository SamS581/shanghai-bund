"""Fill unobserved angular sky behind source occlusions with source-derived
cloud texture only; preserve actual supported pixels and feather transitions.
No real building/road pixels are admitted to the synthesis exemplar data.
"""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import uniform_filter,gaussian_filter,distance_transform_edt
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-overcast-sky-1707';O=J/'signal-overcast-sky-1709';O.mkdir(exist_ok=True)
im=Image.open(A/'sky165-source-private.png').convert('RGBA');W=1920;H=round(im.height*W/im.width);a=np.asarray(im.resize((W,H),Image.Resampling.LANCZOS),dtype=np.float32)/255;rgb=a[:,:,:3];alpha=a[:,:,3];known=alpha>.98;P=144;step=72;r=P//2
valid=uniform_filter(known.astype('f4'),size=P,mode='constant')>.999;valid[:r]=False;valid[-r:]=False;valid[:,:r]=False;valid[:,-r:]=False;centers=np.argwhere(valid);assert len(centers)>20,len(centers)
rng=np.random.default_rng(1709);win=np.hanning(P).astype('f4');window=np.maximum(np.outer(win,win),.0001).astype('f4');hh=H+P;ww=W+P;acc=np.zeros((hh,ww,3),'f4');wt=np.zeros((hh,ww),'f4')
for y in range(0,hh-P+1,step):
 for x in range(0,ww-P+1,step):
  cy,cx=centers[rng.integers(len(centers))];q=rgb[cy-r:cy+r,cx-r:cx+r].copy()
  if rng.random()<.5:q=q[:,::-1]
  if rng.random()<.5:q=q[::-1]
  acc[y:y+P,x:x+P]+=q*window[:,:,None];wt[y:y+P,x:x+P]+=window
syn=(acc/np.maximum(wt[:,:,None],1e-7))[r:r+H,r:r+W]
# match local broad sky color from measured pixels (normalized convolution),
# retain synthetic actual-cloud high frequency. In absence of coverage fall
# back to measured whole-mask median. Preserve source exactly in alpha core.
med=np.median(rgb[known],axis=0);wwgt=gaussian_filter(known.astype('f4'),75)
smooth=np.stack([gaussian_filter(rgb[:,:,k]*known,75)/np.maximum(wwgt,1e-6)for k in range(3)],-1)
smooth=np.where(wwgt[:,:,None]>.015,smooth,med);blur=np.stack([gaussian_filter(syn[:,:,k],42)for k in range(3)],-1);filled=np.clip(smooth+(syn-blur)*1.15,0,1)
# Gradually retain adjacent actual cloud color near internal occlusion edges.
dist,ii=distance_transform_edt(~known,return_indices=True);nearest=rgb[ii[0],ii[1]]
blend=(np.exp(-dist/22.)*.65)[:,:,None];filled=filled*(1-blend)+nearest*blend
a2=alpha[:,:,None];plate=rgb*a2+filled*(1-a2)
# Cloud-deck fallback outside camera frustum, source-derived but spatially
# inferred. Make a seamless periodic tile by blending opposite edge strips.
sz=1024;tile=syn[(H-sz)//2:(H-sz)//2+sz,(W-sz)//2:(W-sz)//2+sz].copy();fe=92
for k in range(fe):
 w=(1-k/fe)**2*.5
 aa=tile[:,k].copy();bb=tile[:,-1-k].copy()
 tile[:,k]=aa*(1-w)+bb*w;tile[:,-1-k]=bb*(1-w)+aa*w
for k in range(fe):
 w=(1-k/fe)**2*.5
 aa=tile[k].copy();bb=tile[-1-k].copy()
 tile[k]=aa*(1-w)+bb*w;tile[-1-k]=bb*(1-w)+aa*w
Image.fromarray(np.uint8(np.clip(tile,0,1)*255+.5)).save(O/'sky-cloud-fallback-tile-private.png')
# Entire interior has no angular holes. Feather only outer camera frustum.
yy,xx=np.mgrid[:H,:W];border=np.minimum.reduce([xx,yy,W-1-xx,H-1-yy]);gate=np.clip(border/(W*.065),0,1);gate=gate*gate*(3-2*gate)
Image.fromarray(np.uint8(np.dstack([plate,gate])*255+.5)).save(O/'sky165-filled-plate-private.png')
Image.fromarray(np.uint8(np.clip(alpha,0,1)*255+.5)).save(O/'observed-sky-confidence-private.png')
out={'W':W,'H':H,'actualStrongPixels':int(known.sum()),'syntheticCloudSupportPixels':int((~known).sum()),'validSourcePatchCenters':len(centers),'patchSizePx':P,'overlapPx':P-step,'trainingSource':'2024 Commons 165 CC BY-SA4.0 by メイド理世; see CP846 attribution and SHA','limits':'Source cloud field only; exact strong observed sky color retained in interior. Unknown areas filled with randomized overlapping actual-cloud patches conditioned on measured low-frequency source color. Inferred areas not actual measured cloud directions. Exterior frustum feather transitions to previous direction-continuous procedural fallback. No foreground or non-sky pixels used.'}
(O/'cloud-plate-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
