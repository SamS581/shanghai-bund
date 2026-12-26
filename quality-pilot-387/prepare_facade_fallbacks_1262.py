"""Source-derived color palettes and soft alpha boundaries. Observed texels
remain the same; nearest color outside support is used only under a narrow
feather and never counted as measured. Architectural fallback is a physical
grid with inferred palette for unobserved surfaces."""
from pathlib import Path
import json,numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt,gaussian_filter
p=Path('quality-pilot-387/north-context-mapillary-1214/lot91-1227')
for key,src in [('intermediate','intermediate-atlas-1261'),('raffles','raffles-atlas-1248')]:
 d=p/src;out=p/(key+'-fallbacks-1262');out.mkdir(exist_ok=True);rows=[];total=[]
 for f in sorted(d.glob('*-rgba.png')):
  a=np.asarray(Image.open(f).convert('RGBA'),'f4')/255;m=a[...,3]>.8;n=int(m.sum())
  if n<100:continue
  pix=a[...,:3][m];total.append(pix)
  lum=pix@np.array([.2126,.7152,.0722]);lo=np.percentile(lum,25);hi=np.percentile(lum,75)
  dark=np.median(pix[lum<=lo],axis=0);mid=np.median(pix,axis=0);lit=np.median(pix[lum>=hi],axis=0)
  dist,idx=distance_transform_edt(~m,return_indices=True);near=a[...,:3][idx[0],idx[1]]
  # Feather inside and at the observed edges, interpolate only up to 4 atlas
  # pixels, never fill as observation. Transparent beyond the feather.
  w=gaussian_filter(m.astype('f4'),sigma=2.0);w[dist>4]=0.;rgba=np.concatenate([near,w[...,None]],-1);Image.fromarray(np.uint8(np.clip(rgba,0,1)*255+.5)).save(out/f.name)
  rows.append({'file':f.name,'observedTexels':n,'featherTexels':int(((w>0)&~m).sum()),'sRGBDark':dark.tolist(),'sRGBMedian':mid.tolist(),'sRGBLit':lit.tolist()})
 pix=np.concatenate(total);l=pix@np.array([.2126,.7152,.0722]);lo=np.percentile(l,25);hi=np.percentile(l,75)
 palette={'dark':np.median(pix[l<=lo],axis=0).tolist(),'median':np.median(pix,axis=0).tolist(),'lit':np.median(pix[l>=hi],axis=0).tolist()}
 (out/'fallback-1262-public.json').write_text(json.dumps({'faces':rows,'sharedSRGBPalette':palette,'limits':'Supported texels unchanged; tiny alpha feather is inferred, not additional observations. Palette provides physically modeled unknown facade color only.'},indent=2));print(key,palette,flush=True)
