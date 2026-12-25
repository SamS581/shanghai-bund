"""Calibrate accurate daylight texture detail to actual dusk stone colors.
Use only already designated training source atlas pixels; exclude occluded
roof, dark windows and luminous dial. Robust per-face stone color ratios
preserve actual daylight masonry detail under dusk without warping silhouette."""
import json,numpy as np
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/customs-tower-native-614');report={}
for k in ['clock-east','clock-north','clock-south','shaft-east','shaft-north','shaft-south']:
 day=np.asarray(Image.open(p/f'{k}-albedo.png').convert('RGBA'),dtype='f4')/255.;H,W=day.shape[:2];du=np.asarray(Image.open(p/f'{k}.png').convert('RGBA').resize((W,H),Image.Resampling.BICUBIC),dtype='f4')/255.
 y,x=np.mgrid[:H,:W];v=1-(y+.5)/H
 DL=day[:,:,:3]@np.array([.2126,.7152,.0722]);UL=du[:,:,:3]@np.array([.2126,.7152,.0722])
 common=(day[:,:,3]>.8)&(du[:,:,3]>.8)
 if k.startswith('shaft'):common&=v>.36
 # stone samples only: restrict brightness ranges to exclude black windows and sky.
 good=common&(DL>.24)&(DL<.78)&(UL>.16)&(UL<.71)
 if good.sum()<100:good=common&(DL>.14)&(UL>.10)&(UL<.82)
 md=np.median(day[:,:,:3][good],axis=0);mu=np.median(du[:,:,:3][good],axis=0);gain=np.clip(mu/np.maximum(md,.08),.60,1.55)
 pred=np.clip(day[:,:,:3]*gain,0,1)
 blend=du[:,:,3]*.20
 if k.startswith('shaft'):blend*=np.clip((v-.36)/.12,0,1)
 pred=pred*(1-blend[...,None])+du[:,:,:3]*blend[...,None]
 alpha=day[:,:,3];rgba=np.dstack([np.uint8(np.clip(pred,0,1)*255),np.uint8(alpha*255)]);Image.fromarray(rgba).save(p/f'{k}-dusk-calibrated.png')
 report[k]={'trainingStoneTexels':int(good.sum()),'dayAlbedoMedianSRGB':md.tolist(),'actualDuskStoneMedianSRGB':mu.tolist(),'rgbGain':gain.tolist(),'limits':'Training source atlas only, approximate calibrated appearance transfer with measured color; material radiance not true relighting measurement.'}
(p/'dusk-calibration-628-private.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
