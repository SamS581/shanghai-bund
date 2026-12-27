"""Separate historic daylight photo derivative adapted by current dusk
training stone color ratios, and refined native observed alpha. Inferred
fallback remains distinct from actual current source photo texture.
"""
from pathlib import Path
import cv2,numpy as np,json
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');out={}
for f in ['9-10','10-11','11-0']:
 d=cv2.imread(str(O/f'hotel-lower-dusk-{f}-private.png'),-1);a0=cv2.imread(str(O/f'hotel-lower-day-{f}-private.png'),-1);a=cv2.resize(a0,d.shape[1::-1],interpolation=cv2.INTER_AREA)
 b,g,r=np.moveaxis(d[:,:,:3].astype(float),2,0);L=.072*b+.715*g+.213*r;B,G,R=np.moveaxis(a[:,:,:3].astype(float),2,0);M=.072*B+.715*G+.213*R
 historicalStone=(M>65)&(R>=B*.93)&(np.max(a[:,:,:3],2)-np.min(a[:,:,:3],2)<55)
 stone=(d[:,:,3]>180)&(a[:,:,3]>180)&(L>95)&historicalStone&(r>=b*.93)&(np.max(d[:,:,:3],2)-np.min(d[:,:,:3],2)<70)
 assert stone.sum()>300
 gain=np.clip(np.median((d[stone,:3]+1.)/(a[stone,:3]+1.),0),.65,1.75)
 # A historical façade atlas remains a separate licensed derivative. Only
 # aggregate encoded source color ratios transfer, not private RGB texels.
 adapt=a0.copy();adapt[:,:,:3]=np.uint8(np.clip((a0[:,:,:3].astype(float)+1)*gain[None,None,:]-1,0,255))
 cv2.imwrite(str(O/f'hotel-lower-dusk-inferred-{f}-private.png'),adapt)
 # Conservative residual foliage exclusion: black leafy fragments over
 # projected historical stone and strongly green samples are unsupported.
 expected=M*np.median(gain);fol=((g>r*1.06)&(g>b*1.09)&(L<120))|((a[:,:,3]>128)&historicalStone&(L<.46*expected))
 ok=(d[:,:,3]>0)&~fol;alpha=cv2.GaussianBlur(ok.astype(np.float32),(0,0),1.2)*ok*(d[:,:,3]/255.0)
 refine=d.copy();refine[:,:,3]=np.uint8(alpha*255);cv2.imwrite(str(O/f'hotel-lower-dusk-observed-clean-{f}-private.png'),refine)
 out[f]={'matchedStoneSamples':int(stone.sum()),'encodedBGRGain':gain.tolist(),'nativeAlphaBefore':int((d[:,:,3]>127).sum()),'nativeAlphaAfter':int((refine[:,:,3]>127).sum()),'historicalSupportedPixels':int((adapt[:,:,3]>127).sum()),'inferredAtlasDimensions':[int(adapt.shape[1]),int(adapt.shape[0])]}
(O/'hotel-dusk-lower-fallback-public.json').write_text(json.dumps({'limits':'An inferred unobserved-region appearance using a rectified 2013 historical daylight texture and current dusk training aggregate encoded stone color ratios, not physical radiometric calibration or current-day measured texture. Actual current dusk source colors remain separate, with conservative foliage removal; held-out images excluded.','historicSource':'Daniel Case CC BY-SA 3.0 https://commons.wikimedia.org/wiki/File:Hotel_Les_Suites_Orient,_Bund_Shanghai.jpg','faces':out},indent=2))
