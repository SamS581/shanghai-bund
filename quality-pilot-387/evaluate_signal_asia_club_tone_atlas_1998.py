"""Independent exact-camera source crop evaluation of bounded color change.
Fixed visible upper facade region and edge diagnostics, no holdout texture
baking or fitting."""
from pathlib import Path
import numpy as np,json,cv2
from PIL import Image
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');out={}
for g in ('0','1'):
 for i in (52,53):
  base=R/f'asia-club-wall{g}-reserve{i}-prior-render-private.png';cand=R/f'asia-club-wall{g}-reserve{i}-tone-render-private.png'
  if not base.exists()or not cand.exists():continue
  m=json.loads((R/f'asia-club-wall{g}-reserve{i}-prior-crop-private.json').read_text());src=Image.open(R/f'asia-club-wall{g}-reserve{i}-private.jpg').convert('RGB').resize(tuple(m['full'])).crop(tuple(m['crop']))
  a=np.asarray(Image.open(base).convert('RGB'),np.float32)/255;b=np.asarray(Image.open(cand).convert('RGB'),np.float32)/255;assert a.shape==b.shape
  z=np.asarray(src.resize((a.shape[1],a.shape[0])),np.float32)/255;h,w=a.shape[:2];r,gc,bl=z.transpose(2,0,1);l=z@np.array([.2126,.7152,.0722]);y,x=np.indices((h,w))
  # Keep upper static source stone/window region, exclude obvious sky and
  # colored foreground foliage. Same fixed source-only mask for both.
  mask=(y<h*.48)&(x>w*.025)&(x<w*.975)&(l>.04)&(~((gc>r*.88)&(gc>bl*1.13)&(l<.48)))&(~((l>.82)&(bl>.72)))
  msk=mask;assert msk.sum()>50
  def edge(im):
   v=im@np.array([.2126,.7152,.0722]);return v-cv2.GaussianBlur(v,(0,0),1.4)
  e=edge(z);rec={'staticPixels':int(msk.sum()),'priorRGBError':float(np.mean(np.abs(a[msk]-z[msk]))),'candidateRGBError':float(np.mean(np.abs(b[msk]-z[msk]))),'priorHighpassError':float(np.mean(np.abs(edge(a)[msk]-e[msk]))),'candidateHighpassError':float(np.mean(np.abs(edge(b)[msk]-e[msk])))}
  out[f'wall{g}reserve{i}']=rec;print(rec,flush=True)
(R/'asia-club-tone-reserve-public.json').write_text(json.dumps({'limits':'Exact calibrated heldout source crop, fixed upper static region, color and highpass diagnostics. Source and model geometry still imperfect. No rendered texture trial selected solely by a metric.','views':out},indent=2))
