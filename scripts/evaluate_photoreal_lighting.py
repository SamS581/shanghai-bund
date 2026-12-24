"""Evaluate independent perspective lighting models on wholly withheld photos.
Raster test uses square scaled intrinsics then restores original aspect for
visual output; evaluation masks are independent static-pixel annotations.
"""
import argparse,json,torch,numpy as np
from pathlib import Path
from PIL import Image
import train_photoreal_adaptive as base
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('model');p.add_argument('out',type=Path);p.add_argument('--side',type=int,default=768);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);torch.set_num_threads(4)
 rows,m=base.data(a.dataset,'holdout',a.side);assert not {r[-1]['photoId'] for r in rows}&{v['photoId'] for v in m['views'] if v['role']=='train'}
 if a.model=='seed':field=base.init(a.dataset,'cpu',500000,2026);step=0
 else:field,step=base.load(a.model,'cpu')
 H=round(a.side*m['size'][1]/m['size'][0]);res=[]
 for row in rows:
  with torch.no_grad():im,tr,_=base.render(field,row,a.side,'cpu','cpu',2)
  target,mask=base.get_image(row,a.side,'cpu');v=base.metrics(im,tr,target,mask);v['photoId']=row[-1]['photoId'];res.append(v);print(v,flush=True)
  for tag,ar in [('render',im.numpy()),('reference',target.numpy()),('mask',np.repeat(mask.numpy()[...,None],3,-1)),('opacity',np.repeat((1-tr.numpy())[...,None],3,-1))]:
   out=Image.fromarray(np.uint8(np.clip(ar,0,1)*255+.5)).resize((a.side,H),Image.Resampling.LANCZOS);out.save(a.out/(row[-1]['photoId']+'-'+tag+'.jpg'),quality=94)
 agg={k:float(np.mean([r[k] for r in res])) for k in ['mae','psnr','ssim','coverage']};rep={'lighting':m['lighting'],'step':step,'points':len(field['means']),'views':res,'aggregate':agg,'limits':'Actual wholly withheld perspectives from same local capture, provider world alignment not proven. Gray background not reconstructed, dynamic pixels excluded by masks.'};(a.out/'metrics.json').write_text(json.dumps(rep,indent=2));print(agg)
if __name__=='__main__':main()
