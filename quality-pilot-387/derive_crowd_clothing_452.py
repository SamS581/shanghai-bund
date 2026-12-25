"""Color-diversify synthetic reusable CC0 apparel atlases only. Existing
skin, fabric grain and shading preserved wherever mask is not selected.
No real visitor likeness or photo texture."""
import json,struct,io,numpy as np,cv2
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/people-445-mint');o=p/'clothes-452';o.mkdir(exist_ok=True)
variants={'walking-pedestrian-woman':[(.61,.55,.53),(.29,.40,.70),(.08,.25,1.18),(.01,.18,.67)],'tourist-with-camera':[(.63,.57,.65),(.36,.40,.85),(.09,.28,.95),(.0,.16,.70)],'chinese-woman-in-casual-clothes':[(.60,.24,.7),(.12,.19,1.25)]};rows=[]
for r in json.load(open(p/'manifest.json'))['models']:
 s=r['slug']
 if s not in variants:continue
 b=(p/r['file']).read_bytes();n=struct.unpack_from('<I',b,12)[0];meta=json.loads(b[20:20+n]);off=n+28;iv=meta['images'][meta['textures'][meta['materials'][0]['pbrMetallicRoughness']['baseColorTexture']['index']]['source']]['bufferView'];v=meta['bufferViews'][iv];a=np.array(Image.open(io.BytesIO(b[off+v.get('byteOffset',0):off+v.get('byteOffset',0)+v['byteLength']])).convert('RGB').resize((1024,1024),Image.Resampling.LANCZOS),'f4')/255
 h=cv2.cvtColor(a,cv2.COLOR_RGB2HSV);H=h[:,:,0]/360;S=h[:,:,1];V=h[:,:,2]
 if s=='walking-pedestrian-woman':mask=((H>.91)|(H<.035))&(S>.31)&(V<.83)
 else:mask=(H>.47)&(H<.68)&(S>(.36 if s=='tourist-with-camera' else .22))&(V>.19)
 # Feather the hard selection at atlas texel scale, not along unselected geometry.
 mask=cv2.GaussianBlur(mask.astype('f4'),(3,3),.55)
 for k,(hue,sat,scale) in enumerate(variants[s]):
  q=h.copy();q[:,:,0]=hue*360;q[:,:,1]=np.clip(S*sat/.55,.0,.93);q[:,:,2]=np.clip(V*scale,0,1);rgb=cv2.cvtColor(q,cv2.COLOR_HSV2RGB);result=np.uint8(np.clip((a*(1-mask[:,:,None])+rgb*mask[:,:,None])*255+.5,0,255));f=o/f'{s}-{k}.jpg';Image.fromarray(result).save(f,quality=94);rows.append({'sourceSlug':s,'variant':k,'file':str(f),'maskFraction':float((mask>.5).mean()),'hue':hue,'saturationScale':sat/.55,'valueScale':scale})
(o/'manifest.json').write_text(json.dumps({'variants':rows,'limits':'Synthetic CC0 clothing tone variants from selected colored fabric texels only. Some exact mesh poses repeat. Not real visitors.'},indent=2));print(len(rows))
