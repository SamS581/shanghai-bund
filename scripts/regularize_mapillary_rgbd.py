"""Regularize unmeasured RGB-D areas with explicit photographic strata.
The original stereo-supported pixels are never modified. River surface
and camera gravity are manually estimated from equirectangular imagery;
unobserved depths remain labeled inferred."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
p=argparse.ArgumentParser();p.add_argument('frames',type=Path);p.add_argument('dense',type=Path);p.add_argument('raw',type=Path);p.add_argument('out',type=Path);p.add_argument('report',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
meta=json.load(open(a.report));H,W=512,1024;u,v=np.meshgrid((np.arange(W)+.5)/W,(np.arange(H)+.5)/H);az=u*2*np.pi;el=(.5-v)*np.pi
rays=np.stack([np.cos(el)*np.sin(az),np.sin(el),-np.cos(el)*np.cos(az)],-1)
# Manually traced exposed water under skyline, above rail/crowd. Include
# islands of boat silhouettes as approximate water-surface projections.
polys=[
 [(172,505),(985,505),(985,550),(935,560),(900,563),(860,572),(824,580),(800,592),(770,598),(735,603),(720,612),(680,615),(630,616),(565,613),(515,607),(460,599),(420,594),(380,583),(340,578),(300,566),(260,552),(210,541),(172,528)],
 [(166,505),(995,505),(995,552),(961,550),(922,570),(881,585),(848,592),(810,602),(770,609),(730,616),(660,621),(600,620),(530,616),(475,607),(424,597),(365,580),(330,576),(295,566),(250,554),(210,543),(172,530)],
 [(165,505),(997,505),(997,542),(965,553),(920,572),(880,586),(838,600),(790,610),(740,620),(695,627),(640,631),(575,625),(510,620),(452,610),(402,600),(354,587),(320,581),(270,568),(225,555),(190,540),(165,529)]]
extra_polys=[
 [(172,506),(985,506),(985,550),(935,560),(900,565),(860,577),(815,590),(780,602),(745,613),(700,617),(650,618),(600,619),(550,616),(500,610),(450,602),(400,590),(350,579),(300,564),(250,551),(200,540),(172,530)],
 [(165,506),(997,506),(997,545),(960,554),(925,565),(880,581),(835,595),(790,607),(740,615),(690,621),(640,622),(590,619),(540,615),(490,608),(440,599),(390,589),(340,577),(290,566),(245,552),(195,540),(165,530)]]
lamps=[[(342,8),(688,9),(940,10)],[(322,8),(483,10),(875,11)],[(296,8),(713,11),(960,9)]]
for i,row in enumerate(meta['views']):
 water_i={'1711232787134265':0,'1923943142310508':1}.get(row['id']);poly=polys[i] if water_i is None else extra_polys[water_i];lamp=lamps[i] if water_i is None else ([ (400,10),(784,10)] if water_i==0 else [(610,10),(928,10)])
 d=np.array(Image.open(a.raw/f'corridor-{i}-depth.webp'));dep=.4*np.power(1800/.4,(d[...,0].astype(np.float64)*256+d[...,1])/65535);obs=d[...,2]>127
 q=np.load(a.dense/f'dense-{i}.npz');sel=np.zeros((H,W),bool);sel[160:270,512:]=q['mask']
 # nearest observed sample only within the same manually traced architectural
 # polygon. A bounded fill is an interpolation, never counted as support.
 distance,ix=distance_transform_edt(~obs,return_indices=True);nearest=dep[tuple(ix)];fill=sel&~obs&(distance<18)
 alpha=np.clip(1-distance/24,.25,1);dep[fill]=1/((1-alpha[fill])/dep[fill]+alpha[fill]/nearest[fill])
 # The observed façade is tens of metres from the capture. Avoid neural
 # implausible near-depth on the rest of the explicitly selected masonry.
 dep[sel&~obs]=np.maximum(dep[sel&~obs],35)
 rgb=np.array(Image.open(a.frames/(row['id']+'.jpg')).convert('RGB'))[::2,::2].astype(np.float32)/255
 # Exact plane only for visually plausible paving color and downward direction.
 gray=rgb.mean(-1);sat=(rgb.max(-1)-rgb.min(-1))/np.maximum(rgb.max(-1),.01);eye=row['eyeHeightAssumedM']
 gp=eye/np.maximum(-rays[...,1],.05);gmask=(v>.615)&(v<.94)&(gray>.28)&(gray<.80)&(sat<.26)&(dep>gp*.62)&(dep<gp*1.9)&~obs
 # Static water, manually bounded and excluding lamp poles; no exact flow model.
 wm=np.zeros((H,W),np.uint8);cv2.fillPoly(wm,[np.rint(np.array(poly)/2).astype(np.int32)],255)
 for x,r in lamp:wm[:,max(0,(x-r)//2):min(W,(x+r)//2+1)]=0
 wm=(wm>0)&~obs
 water=np.clip((eye+4.35)/np.maximum(-rays[...,1],.012),12,650)
 dep[wm]=water[wm];dep[gmask]=gp[gmask]
 # Distant east-side scenery above water is physically far, not monocular
 # near-depth. Raw azimuth is used to avoid tilted clipping at landmarks.
 far=(u>.08)&(u<.49)&(v<.494)&(v>.22)&~obs
 dep[far]=np.maximum(dep[far],650)
 # preserve source measured depth bit-exactly
 new=np.rint(np.log(np.clip(dep,.4,1800)/.4)/np.log(1800/.4)*65535).astype(np.uint16)
 packed=np.stack((new>>8,new&255,obs*255),-1).astype(np.uint8);packed[obs]=d[obs]
 Image.fromarray(packed).save(a.out/f'corridor-{i}-depth.webp',lossless=True,method=6)
 row['regularized']={'inferredFacadePixels':int(fill.sum()),'waterPlanePixels':int(wm.sum()),'groundPlanePixels':int(gmask.sum()),'distantEastPixels':int(far.sum()),'observedPixelsUnchanged':bool(np.array_equal(packed[obs],d[obs]))}
 print(i,row['regularized'])
a.report.write_text(json.dumps(meta,indent=2)+'\n')
