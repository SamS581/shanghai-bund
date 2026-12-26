"""Use only previously used CC0 April 2026 wide #3 to estimate the
historic HSBC facade's warm floodlight color and height profile. Modern
close west-00/01 and wider west-02 never enter this training measurement.
Camera pose for #3 rejected, so these are image-space radiance statistics
not measured world illuminance or fixture placement."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'modern-west-night-1187';im=Image.open(p/'night-new-960/dvtor-2026-3.jpg').convert('RGB');W,H=im.size;a=np.asarray(im,'f4')/255
# Coordinates at 1200 px reference. Conservative limited to visible HSBC facade,
# no roof sky, tree, people or neighboring Customs shell. Photographic color
# varies with tone mapping; only color direction/region contrast derived.
regions={'upperFacade':[(38,308),(112,308),(112,320),(38,320)],'lowerFacade':[(38,320),(112,320),(112,337),(38,337)],'centralPortico':[(77,311),(106,311),(106,338),(77,338)],'dome':[(82,278),(116,278),(116,293),(82,293)]}
rows={};proof=im.resize((1200,round(H*1200/W)));dr=ImageDraw.Draw(proof)
for k,xy in regions.items():
 xy=np.array(xy);M=Image.new('L',(W,H));ImageDraw.Draw(M).polygon([tuple(v*W/1200) for v in xy],fill=255);A=a[np.asarray(M)>0];lum=A@np.array([.2126,.7152,.0722]);sel=(A[:,0]>A[:,2]*1.15)&(lum>np.quantile(lum,.40))&(lum<.96);B=A[sel];med=np.median(B,axis=0);lin=np.where(med<=.04045,med/12.92,((med+.055)/1.055)**2.4);rows[k]={'pixels':int(len(B)),'medianSRGB':med.tolist(),'normalizedLinearColor':(lin/max(lin.max(),1e-5)).tolist(),'medianLum':float(np.median(B@np.array([.2126,.7152,.0722]))),'wholeRegionLumQuantiles':np.quantile(lum,[.25,.5,.75,.9]).tolist()};dr.polygon([tuple(v) for v in xy],outline='cyan',width=2);dr.text(tuple(xy[0]+[0,-12]),k,fill='cyan',stroke_width=1,stroke_fill='black')
r={'source':'https://commons.wikimedia.org/wiki/File:Shanghai_Bund_at_night_20260417_(3).jpg','license':'CC0','regions':rows,'limits':'Training-only approximate image-space stone and dome radiance colors, no calibrated illumination, no accepted camera geometry or fixture locations; all three modern independent sources excluded.'};(d/'hsbc-warm-1192-public.json').write_text(json.dumps(r,indent=2));proof.crop((10,240,190,380)).resize((900,700)).save(d/'hsbc-warm-1192-proof-private.jpg',quality=94);print(json.dumps(r,indent=2))
