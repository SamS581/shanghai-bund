"""Evaluate heldout skyline colors and silhouettes for standard alpha 3DGS.
Do not treat transparent sky/river as missing architecture: assess
false-positive opacity separately, and compare colors only in observed
building regions (original role assignment frozen before training).
"""
import argparse,json
from pathlib import Path
import numpy as np, torch
from PIL import Image
import train_photoreal_adaptive as base
def main():
 ap=argparse.ArgumentParser();ap.add_argument('dataset');ap.add_argument('model');ap.add_argument('out',type=Path);ap.add_argument('--side',type=int,default=768);a=ap.parse_args()
 torch.set_num_threads(4);a.out.mkdir(exist_ok=True,parents=True);p,step=base.load(a.model,'cpu');rows,m=base.data(a.dataset,'holdout',a.side);results=[];bg=np.array([.42,.44,.47],np.float32)
 for row in rows:
  with torch.no_grad():im,tr,_=base.render(p,row,a.side,'cpu','cpu',2)
  raw=Image.open(row[3]).convert('RGBA')
  target=np.asarray(raw.convert('RGB').resize((a.side,a.side),Image.Resampling.LANCZOS),np.float32)/255
  alpha=np.asarray(raw.getchannel('A').resize((a.side,a.side),Image.Resampling.BOX),np.float32)/255;predAlpha=1-tr.numpy();pred=im.numpy();premult=pred-tr.numpy()[...,None]*bg
  truthAlpha=alpha>=.99;eligible=truthAlpha;covered=predAlpha>=.5;intersection=eligible&covered
  straight=np.clip(premult/np.maximum(predAlpha[...,None],1e-5),0,1)
  result={'name':row[0],'photoId':row[-1]['photoId'],'staticPixels':int(eligible.sum()),'coveredColorMAE':float(np.mean(abs(straight-target)[intersection])) if intersection.any() else None,
    'staticCoverage':float(intersection.sum()/max(1,eligible.sum())),'alphaIoU':float(intersection.sum()/max(1,(eligible|covered).sum())),
    'alphaMAE':float(np.mean(abs(predAlpha-alpha))),'opaqueLeakage':float(np.mean(predAlpha[alpha<.01])),'premultMAE':float(np.mean(abs(premult-target*alpha[...,None])))}
  results.append(result);print(json.dumps(result),flush=True)
  for tag,data in [('render',pred),('reference',target),('alpha-target',target*alpha[...,None]+(1-alpha[...,None])*bg),('opacity',np.repeat(predAlpha[...,None],3,axis=2))]:
   Image.fromarray(np.uint8(np.clip(data,0,1)*255+.5)).save(a.out/(row[0][:-4]+'-'+tag+'.jpg'),quality=92)
 agg={k:float(np.mean([r[k] for r in results if r[k] is not None])) for k in ['coveredColorMAE','staticCoverage','alphaIoU','alphaMAE','opaqueLeakage','premultMAE']}
 (a.out/'metrics.json').write_text(json.dumps({'model':Path(a.model).name,'side':a.side,'points':len(p['means']),'views':results,'aggregate':agg,'limits':'Reference alpha is derived from actual heldout RGB and the specified silhouette process; geometry-conditioned masks are not independent shape ground truth. Imperfect boundaries and occluded buildings. RGB and opacity metrics not a full realism guarantee.'},indent=2));print(agg)
if __name__=='__main__':main()
