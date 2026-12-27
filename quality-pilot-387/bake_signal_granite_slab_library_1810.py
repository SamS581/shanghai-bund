"""Build physically shaded slab material from manually isolated unmoving native photo patches.
Only actual stone inside unoccluded training patches is included, no people, grout or generated scenery.
Relative photometric color normalized to target reflectance surrogate, not measured absolute albedo.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-deck-native-ground-1808';O=J/'signal-granite-slab-library-1810';O.mkdir(exist_ok=True)
# Native orthographic samples in actual source image coordinates, hand selected after checking
# patch visibility and absence of people. Distinct photographed slabs, not repeated generated examples.
light=[(83,(10,90,62,245)),(83,(80,90,130,245)),(83,(150,90,205,245)),(83,(220,90,272,245)),(83,(630,90,680,244)),(83,(700,90,748,244)),(83,(760,88,816,245)),(83,(830,86,885,242)),(83,(5,268,58,425)),(83,(75,268,132,425)),(83,(150,270,205,425)),(77,(118,88,169,233)),(77,(183,90,244,237)),(77,(256,91,311,240)),(77,(728,103,775,230)),(77,(790,104,840,234))]
dark=[(83,(491,10,546,73)),(77,(625,106,686,245)),(73,(115,180,160,330)),(73,(140,440,195,600)),(73,(170,650,215,795)),(86,(485,75,626,229)),(86,(665,75,800,229)),(86,(490,260,625,414))]
tileW,tileH,pad=128,256,5;cellW,cellH=tileW+2*pad,tileH+2*pad
def linear(s):return np.where(s<=.04045,s/12.92,((s+.055)/1.055)**2.4)
def srgb(s):return np.where(s<=.0031308,12.92*s,1.055*np.maximum(s,0)**(1/2.4)-.055)
out={'limits':'Actual manually checked stone-only patches from existing training orthographic photos. Patches resized to a physical 0.6×1.2m slab library; absolute albedo normalization approximate because source photos include lighting/exposure. Stone color variations and micro/macro mottling are source-derived, no visible persons, no photograph emission. Grout dimensions estimated separately from visible seams.','tilePixels':[tileW,tileH],'tilePadPixels':pad,'atlasCellsXY':[4,4],'slabLongitudinalM':.61,'slabAcrossM':1.20,'sources':{}}
for name,patches,target in [('light',light,.32),('dark',dark,.16)]:
 imgs=[];meta=[]
 for row,box in patches:
  a=np.array(Image.open(A/f'ortho{row}-private.png').crop(box));assert (a[:,:,3]>220).mean()>.98,(name,row,box);rgb=np.asarray(Image.fromarray(a[:,:,:3]).resize((tileW,tileH),Image.Resampling.LANCZOS),float)/255;imgs.append(linear(rgb));meta.append({'row':row,'sourceRectXYXY':list(box),'medianSourceRgb':np.median(a[:,:,:3].reshape(-1,3),axis=0).tolist(),'alphaSupport':float((a[:,:,3]>220).mean())})
 median=float(np.median(np.stack(imgs)));gain=target/max(median,.01);out['sources'][name]={'distinctPatches':len(imgs),'estimatedAlbedoMedian':target,'globalLinearGain':gain,'patches':meta}
 texture=np.empty((4*cellH,4*cellW,3),np.uint8);rough=np.empty((4*cellH,4*cellW),np.uint8);height=np.empty_like(rough)
 for k in range(16):
  q=imgs[k%len(imgs)].copy()
  if k>=len(imgs):q=q[::-1,::-1]
  q=np.clip(q*gain,.04,.80);lum=q@np.array([.2126,.7152,.0722]);hi=lum-gaussian_filter(lum,3.0);h=np.clip(.5+hi*4,.03,.97);r=np.clip(.76-hi*.40,.65,.86)
  y0=k//4*cellH;x0=k%4*cellW
  texture[y0:y0+cellH,x0:x0+cellW]=np.uint8(np.clip(srgb(np.pad(q,((pad,pad),(pad,pad),(0,0)),mode='edge'))*255,0,255))
  height[y0:y0+cellH,x0:x0+cellW]=np.uint8(np.pad(h,((pad,pad),(pad,pad)),mode='edge')*255);rough[y0:y0+cellH,x0:x0+cellW]=np.uint8(np.pad(r,((pad,pad),(pad,pad)),mode='edge')*255)
 Image.fromarray(texture).save(O/f'{name}-slabs-albedo-private.png');Image.fromarray(rough).save(O/f'{name}-slabs-rough-private.png');Image.fromarray(height).save(O/f'{name}-slabs-microheight-private.png')
out['atlasPixels']=[4*cellW,4*cellH]
# Observed seam spacing measured from actual row 83 and 77 orthographic crops with world-coordinate scale.
out['manualSeamEvidence']=[{'row':83,'longitudinalSeamPixelSpacing':70,'alongMetersPerPixel':.00881539,'longitudinalSpacingM':.6171,'acrossSeamPixels':178.5,'acrossMetersPerPixel':.00667408,'acrossSpacingM':1.1913},{'row':77,'longitudinalSeamPixelSpacing':70.5,'alongMetersPerPixel':.00852935,'longitudinalSpacingM':.6013,'acrossSeamPixels':180.75,'acrossMetersPerPixel':.00667408,'acrossSpacingM':1.2064}]
(O/'slab-library-public.json').write_text(json.dumps(out,indent=2));print('source patches',len(light),len(dark),'atlas size',out['atlasPixels'])
