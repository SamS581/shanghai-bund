"""Independent owner boat color holdouts with per-view intrinsics and the
fixed geographic alignment. Geometry calibration itself used the prior SfM
network, but neither image was used for appearance optimization."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from PIL import Image
from scipy.spatial.transform import Rotation
import train_photoreal_adaptive as base
def main():
 p=argparse.ArgumentParser();p.add_argument('dataset',type=Path);p.add_argument('out',type=Path);p.add_argument('models',nargs='+');p.add_argument('--side',type=int,default=768);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);S=a.side;torch.set_num_threads(4);m=json.load(open(a.dataset/'manifest.json'));views=[v for v in m['views'] if v['role']=='holdout'];assert len(views)==2;report={};bg=np.array([.42,.44,.47],np.float32)
 for model in a.models:
  model=Path(model);f,_=base.load(model,'cpu');res=[]
  for v in views:
   name=v['name'];W,H=v['size'];K0=np.array(v['K']);K=np.array([[K0[0,0]*S/W,0,(K0[0,2]+.5)*S/W-.5],[0,K0[1,1]*S/H,(K0[1,2]+.5)*S/H-.5],[0,0,1]],np.float32);R=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();V=np.eye(4,dtype=np.float32);V[:3,:3]=R;V[:3,3]=v['translation'];row=(name,V,K,a.dataset/'holdout/images'/name,a.dataset/'holdout/masks'/(name+'.png'),v)
   target,mask=base.get_image(row,S,'cpu')
   with torch.no_grad():im,tr,_=base.render(f,row,S,'cpu','cpu',2)
   met=base.metrics(im,tr,target,mask);met['name']=name;res.append(met);print(model.name,met,flush=True)
   for tag,arr in [('render',im.numpy()),('reference',target.numpy()),('opacity',np.repeat((1-tr.numpy())[...,None],3,-1))]:
    Image.fromarray(np.uint8(np.clip(arr,0,1)*255+.5)).resize((S,round(S*H/W)),Image.Resampling.LANCZOS).save(a.out/(model.stem+'-'+Path(name).stem+'-'+tag+'.jpg'),quality=94)
  report[model.name]={'points':len(f['means']),'views':res,'aggregate':{k:float(np.mean([r[k] for r in res if r[k] is not None])) for k in ['mae','psnr','coverage','covered_mae','ssim']}}
 (a.out/'report.json').write_text(json.dumps({'models':report,'limits':'Private owner-color holdouts; camera geometry from original relative SfM registration. Masks broadly selected static skyline. Color holdout independent of optimization, geometry calibration not fully independent.'},indent=2))
if __name__=='__main__':main()
