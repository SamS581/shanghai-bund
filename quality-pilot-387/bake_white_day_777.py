"""Inferred daytime reflectance detail for white public-service frontage.
Only supported actual dusk photograph's high-frequency unlit masonry /
dark neutral glass texture is transferred to physical PBR materials.
Remove yellow/bright emitting window pixels and guessed color cast; no
actual daytime radiance or new source claim."""
from pathlib import Path
import numpy as np,json
from PIL import Image
from scipy.ndimage import gaussian_filter
p=Path('quality-pilot-387/white-facade-front-707');A=np.array(Image.open(p/'front-native-710-rgba.png').convert('RGBA'));rgb=A[...,:3].astype('f4')/255;alpha=A[...,3]>128;linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4);lum=linear@np.array([.2126,.7152,.0722]);srgbLum=rgb@np.array([.2126,.7152,.0722]);sat=rgb.max(-1)-rgb.min(-1);warm=(rgb[...,0]-rgb[...,2]>.20)&(rgb[...,1]>.34)
def srgb(x):return np.uint8(np.clip(np.where(x<=.0031308,12.92*x,1.055*np.power(np.maximum(x,0),1/2.4)-.055)*255,0,255))
def transfer(mask,base,scale,range0,file):
 w=mask.astype('f4');den=gaussian_filter(w,8.);local=gaussian_filter(lum*w,8.)/np.maximum(den,1e-6);ratio=np.clip(lum/np.maximum(local,.018),range0[0],range0[1]);detail=1+scale*(ratio-1);# broad tone variation bounded, remove overall dusk source light/chroma
 med=float(np.median(lum[mask]));broad=np.clip(lum/med,.75,1.25);tone=detail*(.88+.12*broad);tex=np.broadcast_to(np.array(base)[None,None,:],rgb.shape)*tone[...,None];valid=mask&(den>.20);a=np.uint8(np.clip(gaussian_filter(valid.astype('f4'),.65)*255,0,255));img=np.dstack((srgb(tex),a));Image.fromarray(img).save(p/file);return int(valid.sum()),med
# Keep stone-like relatively bright neutral surfaces, and dark gray
# glass/metal. Exclude actual lit orange lobby/window radiance.
stone=alpha&(srgbLum>.34)&(srgbLum<.76)&(sat<.22)&~warm
glass=alpha&(srgbLum>.055)&(srgbLum<.43)&(sat<.17)&~warm
ns,ms=transfer(stone,[.47,.465,.45],.76,(.66,1.35),'inferred-day-stone-777-rgba.png');ng,mg=transfer(glass,[.11,.13,.15],.85,(.38,1.65),'inferred-day-glass-777-rgba.png');r={'stoneSupportedDetailTexels':ns,'glassSupportedDetailTexels':ng,'sourceStoneMedianLinearLuminance':ms,'sourceGlassMedianLinearLuminance':mg,'limits':'Source-supported static dusk detail only, daytime base colors and physically shaded glass are inferred. Emissive windows excluded, no independent daylight reference yet. Not a recovered actual daytime photo.'};(p/'inferred-day-777-public.json').write_text(json.dumps(r,indent=2));print(r)
