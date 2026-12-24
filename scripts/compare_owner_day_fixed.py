"""Compare alternate night fields using identical eligible pixels, never let a
candidate's increased opacity redefine the RGB benchmark. Owner boat images
also provide conservatively selected sky/water false-opacity regions."""
import argparse,json
from pathlib import Path
import numpy as np,torch
from PIL import Image
from scipy.spatial.transform import Rotation
import train_photoreal_adaptive as base
def main():
 p=argparse.ArgumentParser();p.add_argument('owner',type=Path);p.add_argument('promenade',type=Path);p.add_argument('farManifest',type=Path);p.add_argument('rigid',type=Path);p.add_argument('out',type=Path);p.add_argument('models',nargs='+');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);S=768;torch.set_num_threads(4);O=np.array(json.load(open(a.farManifest))['worldOriginM']);g=json.load(open(a.rigid))['results']['day'];W=np.array(g['worldFromRelativeModel']);pivot=np.array(g['pivotWorldM']);bg=np.array([.42,.44,.47],np.float32);models=[(Path(p).stem,base.load(p,'cpu')[0]) for p in a.models];records=[]
 m=json.load(open(a.owner/'manifest.json'));ownerRows=[]
 for v in m['views']:
  if v['role']!='holdout':continue
  name=v['name'];w,h=v['size'];K0=np.array(v['K']);K=np.array([[K0[0,0]*S/w,0,(K0[0,2]+.5)*S/w-.5],[0,K0[1,1]*S/h,(K0[1,2]+.5)*S/h-.5],[0,0,1]],np.float32);V=np.eye(4,dtype=np.float32);V[:3,:3]=Rotation.from_quat(np.array(v['quatWXYZ'])[[1,2,3,0]]).as_matrix();V[:3,3]=-V[:3,:3]@(np.asarray(v['cameraWorldM'])-O);ownerRows.append((name,V,K,a.owner/'holdout/images'/name,a.owner/'holdout/masks'/(name+'.png'),v))
 pr,_=base.data(a.promenade,'holdout',S);pRows=[]
 for rr in pr:
  row=list(rr);row[1]=row[1].copy();R=row[1][:3,:3]@W.T;C=pivot+W@(np.array(row[-1]['cameraWorldM'])-pivot);row[1][:3,:3]=R;row[1][:3,3]=-R@(C-O);pRows.append(tuple(row))
 for kind,rows in [('owner',ownerRows),('promenade',pRows)]:
  for row in rows:
   target,mask=base.get_image(row,S,'cpu');target=target.numpy();mask=mask.numpy();fixed=None;met={'kind':kind,'id':row[-1]['photoId'],'models':{}}
   for name,field in models:
    with torch.no_grad():im,tr,_=base.render(field,row,S,'cpu','cpu',2)
    pred=im.numpy();t=tr.numpy();alpha=1-t;straight=np.clip((pred-t[...,None]*bg)/np.maximum(alpha[...,None],1e-6),0,1)
    if fixed is None:fixed=mask&(alpha>.65);outside=mask&(alpha<.05)
    mae=lambda val,qr:float(np.mean(abs(val-target)[qr])) if qr.any() else None
    rr={'fixedSupportedColorMAE':mae(straight,fixed),'fixedSupportedCompositeMAE':mae(pred,fixed),'alphaCoverageOnFixed':float(np.mean(alpha[fixed]>.5)),'meanOpacityOutsidePrior':float(np.mean(alpha[outside])) if outside.any() else None}
    if kind=='owner':
     rr['staticCompositeMAE']=mae(pred,mask);id=row[-1]['photoId'];top,bottom=(110,460);yy=np.arange(S)[:,None]/S*600;sky=np.broadcast_to(yy<top,alpha.shape);water=np.broadcast_to(yy>bottom,alpha.shape)
     rr['skyOpacity']=float(alpha[sky].mean());rr['waterOpacity']=float(alpha[water].mean());rr['selectedArchitectureCoverage']=float((alpha[mask]>.5).mean())
    met['models'][name]=rr
    Image.fromarray(np.uint8(np.clip(pred,0,1)*255+.5)).resize((S,S*3//4),Image.Resampling.LANCZOS).save(a.out/(kind+'-'+row[-1]['photoId']+'-'+name+'.jpg'),quality=93)
   met['fixedPixels']=int(fixed.sum());records.append(met);print(met,flush=True)
 agg={}
 for kind in ['owner','promenade']:
  vv=[q for q in records if q['kind']==kind];agg[kind]={}
  for name,_ in models:
   keys=vv[0]['models'][name].keys();agg[kind][name]={k:float(np.average([q['models'][name][k] for q in vv if q['models'][name][k] is not None],weights=[q['fixedPixels'] for q in vv if q['models'][name][k] is not None])) for k in keys if any(q['models'][name][k] is not None for q in vv)}
 (a.out/'report.json').write_text(json.dumps({'views':records,'aggregate':agg,'limits':'Fixed baseline-supported pixels for every model. Owner sky/water regions approximate; use architecture mask metrics for selection. Promenade outside-prior opacity is only a leakage diagnostic, since prior reconstruction may be incomplete. Same shared world geometry scale and pose.'},indent=2));print(agg,flush=True)
if __name__=='__main__':main()
