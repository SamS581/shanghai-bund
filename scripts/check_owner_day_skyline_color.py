"""Confirm owner-derived daytime color against independent alternate-day
Mapillary holdouts, which were never used for owner photo recoloring."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from PIL import Image
import train_photoreal_adaptive as base
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('baseline',type=Path);p.add_argument('candidate',type=Path);p.add_argument('farManifest',type=Path);p.add_argument('rigid',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);S=768;torch.set_num_threads(4)
 O=np.asarray(json.load(open(a.farManifest))['worldOriginM']);g=json.load(open(a.rigid))['results']['day'];W=np.array(g['worldFromRelativeModel']);P=np.array(g['pivotWorldM']);held,m=base.data(a.dataset,'holdout',S);models=[base.load(f,'cpu')[0] for f in [a.baseline,a.candidate]];res=[];bg=np.array([.42,.44,.47],np.float32)
 for row0 in held:
  row=list(row0);row[1]=row[1].copy();R=row[1][:3,:3]@W.T;C=P+W@(np.asarray(row[-1]['cameraWorldM'])-P);row[1][:3,:3]=R;row[1][:3,3]=-R@(C-O);target,mask=base.get_image(row,S,'cpu');target=target.numpy();mask=mask.numpy();met={'photoId':row[-1]['photoId']}
  for name,model in zip(['baseline','candidate'],models):
   with torch.no_grad():im,t,_=base.render(model,row,S,'cpu','cpu',2)
   pred=im.numpy();t=t.numpy();valid=mask&((1-t)>.65);straight=np.clip((pred-t[...,None]*bg)/np.maximum(1-t[...,None],1e-6),0,1);met[name+'MAE']=float(np.mean(abs(straight-target)[valid])) if valid.any() else None;met['supportedPixels']=int(valid.sum());Image.fromarray(np.uint8(np.clip(pred,0,1)*255+.5)).resize((S,S*3//4),Image.Resampling.LANCZOS).save(a.out/(row[-1]['photoId']+'-'+name+'.jpg'),quality=93)
  res.append(met);print(met,flush=True)
 agg={k:float(np.average([v[k] for v in res],weights=[v['supportedPixels'] for v in res])) for k in ['baselineMAE','candidateMAE']}
 (a.out/'report.json').write_text(json.dumps({'views':res,'aggregate':agg,'limits':'Independent Mapillary daylight holdout photos; different date and sky/weather than owner 2025 captures. Weight by supported static pixels. No change to geometry.'},indent=2));print(agg,flush=True)
if __name__=='__main__':main()
