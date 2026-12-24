"""Static spherical plane-sweep from 10 training cameras, then independent
neighbor depth consistency. Held-out cameras are never loaded for geometry/color.
No provider points are used as depth targets; the provider camera prior is shared.
"""
import argparse,json,os,sys,time
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import median_filter
from concurrent.futures import ProcessPoolExecutor
from prepare_mapillary_pilot import rays,project
W,H=640,320
LEVELS=np.geomspace(.65,1600,145).astype(np.float32)
def remap(img,x,y,interp=cv2.INTER_LINEAR):return cv2.remap(img,x,y,interp,borderMode=cv2.BORDER_WRAP)
def warp(r,d,t,sw,sh):
    v=r*d+t
    return project(v,sw,sh)
def images(root,poses):
    arr=[]
    for p in poses:
        id=p['id'];im=cv2.imread(str(root/(id+'-rgb.webp')));im=cv2.resize(im,(W*2,H*2),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)/255
        # Mean-subtracted texture plus mild raw-intensity component.
        mean=cv2.boxFilter(gray,-1,(13,13));std=np.sqrt(np.maximum(cv2.boxFilter(gray*gray,-1,(13,13))-mean*mean,.00009))
        norm=np.clip((gray-mean)/np.maximum(std,.025),-3,3)
        lab=cv2.imread(str(root/(id+'-labels.png')),cv2.IMREAD_GRAYSCALE)
        lab=cv2.resize(lab,(W*2,H*2),interpolation=cv2.INTER_NEAREST)
        dyn=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((9,9),np.uint8))
        good=(dyn==0)&(lab!=10)&(lab!=255)
        # Cut out bottom camera/operator stitching region regardless of class.
        good[int(H*2*.94):]=False
        arr.append((gray,norm,std,lab,good.astype(np.uint8)))
    return arr
def neighbors(C,i):
    dist=np.linalg.norm(C-C[i],axis=1);order=[j for j in np.argsort(dist) if j!=i]
    near=order[:2];far=[j for j in order[2:] if 5<dist[j]<21]
    return [int(j) for j in near+far[:2]]
def sweep(arg):
    root,out,poses,i=arg;cv2.setNumThreads(1)
    C=np.array([p['cameraLocalM'] for p in poses],np.float32);R=np.array([p['rotationCameraToWorld'] for p in poses],np.float32)
    ims=images(root,poses);rr=rays(W,H);world=rr@R[i].T;ids=neighbors(C,i)
    u,v=np.meshgrid((np.arange(W,dtype=np.float32)+.5)*2-.5,(np.arange(H,dtype=np.float32)+.5)*2-.5)
    gray,norm,std,lab,good=ims[i]
    rg=remap(gray,u,v);rn=remap(norm,u,v);rs=remap(std,u,v);rl=remap(lab,u,v,cv2.INTER_NEAREST);ok=remap(good,u,v,cv2.INTER_NEAREST)>0
    transformed=[(world@R[j],(C[i]-C[j])@R[j]) for j in ids]
    costs=np.empty((len(LEVELS),H,W),np.float32)
    for k,d in enumerate(LEVELS):
        err=[]
        for j,(rot,trans) in zip(ids,transformed):
            gg,nn,ss,ll,valid=ims[j];x,y=warp(rot,d,trans,W*2,H*2)
            m=remap(valid,x,y,cv2.INTER_NEAREST)>0;ygray=remap(gg,x,y);yn=remap(nn,x,y)
            raw=np.minimum(abs(ygray-rg),.35)*2.0+np.minimum(abs(yn-rn),2.)*.27
            # Aggregation avoids single-pixel matches and moving-object leakage.
            mask=(m&ok).astype(np.float32);cnt=cv2.boxFilter(mask,-1,(5,5))
            cost=cv2.boxFilter(raw*mask,-1,(5,5))/np.maximum(cnt,.001)
            err.append(np.where(cnt>.70,cost,3.))
        es=np.sort(np.stack(err),axis=0)
        costs[k]=.45*es[0]+.55*es[1]+.06*es[2]
    bestidx=costs.argmin(0);best=np.take_along_axis(costs,bestidx[None],0)[0]
    separated=np.abs(np.arange(len(LEVELS))[:,None,None]-bestidx)>3
    second=np.min(np.where(separated,costs,10),axis=0)
    prev=np.take_along_axis(costs,np.maximum(bestidx-1,0)[None],0)[0];nxt=np.take_along_axis(costs,np.minimum(bestidx+1,len(LEVELS)-1)[None],0)[0]
    sub=np.clip(.5*(prev-nxt)/np.maximum(prev-2*best+nxt,1e-5),-.7,.7)
    dep=(LEVELS[0]*np.power(LEVELS[1]/LEVELS[0],bestidx+sub)).astype(np.float32)
    smooth=median_filter(dep,size=3);near=np.abs(dep-smooth)<np.maximum(.17,.18*dep)
    # Exclude poorly constrained views along the camera baseline. Need at least
    # one significant projected baseline among the selected neighbors.
    parallax=np.max([np.linalg.norm(np.cross(world,C[j]-C[i]),axis=-1) for j in ids],axis=0)/np.maximum(dep,.1)
    valid=ok&(bestidx>0)&(bestidx<len(LEVELS)-1)&(best<.40)&(second-best>.019)&(rs>.013)&near&(parallax>.004)
    np.savez_compressed(out/(poses[i]['id']+'-raw.npz'),depth=dep,valid=valid,static=ok,lab=rl,best=best,margin=second-best)
    print('sweep',i,poses[i]['id'],'static',int(ok.sum()),'candidate',int(valid.sum()),flush=True)
    return i
def validate(root,out,poses):
    C=np.array([p['cameraLocalM'] for p in poses],np.float32);R=np.array([p['rotationCameraToWorld'] for p in poses],np.float32)
    rr=rays(W,H);raw=[np.load(out/(p['id']+'-raw.npz')) for p in poses];stats=[]
    for i,(p,q) in enumerate(zip(poses,raw)):
        dep=q['depth'];world=rr@R[i].T;X=C[i]+world*dep[...,None];agree=np.zeros((H,W),np.uint8)
        for j in neighbors(C,i):
            r=raw[j];v=(X-C[j])@R[j];d=np.linalg.norm(v,axis=-1);u,y=project(v,W,H)
            other=remap(r['depth'],u,y,cv2.INTER_NEAREST);ok=remap(r['valid'].astype(np.uint8),u,y,cv2.INTER_NEAREST)>0
            agree+=ok&(abs(other-d)<np.maximum(.20,.075*d))
        valid=q['valid']&(agree>=1)
        # Keep physically contiguous regions only; this is not hole filling.
        _,lab,st,_=cv2.connectedComponentsWithStats(valid.astype(np.uint8));valid=(lab>0)&(st[lab,cv2.CC_STAT_AREA]>=5)
        near=valid&(dep<20);row={'id':p['id'],'staticPixels':int(q['static'].sum()),'candidatePixels':int(q['valid'].sum()),'crossSupportedPixels':int(valid.sum()),'twoNeighborPixels':int((valid&(agree>=2)).sum()),'nearPixelsUnder20M':int(near.sum())}
        stats.append(row);print('validate',row,flush=True)
        np.savez_compressed(out/(p['id']+'-dense.npz'),depth=dep,valid=valid,agree=agree,world=X,lab=q['lab'],static=q['static'])
    report={'source':'andreymaznyak / Mapillary imagery CC BY-SA 4.0; frozen provider camera poses','resolution':[W,H],'depthRangeM':[float(LEVELS[0]),float(LEVELS[-1])],'trainIds':[p['id'] for p in poses],'limits':'Static segmentation is approximate; independent neighbor depth agreement on same training images is internal consistency, not ground truth. Entire holdout views excluded. No depth added to unsupported pixels.','views':stats}
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
def main():
    p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('out',type=Path);p.add_argument('--jobs',type=int,default=3);p.add_argument('--expected-train',type=int,default=10);p.add_argument('--only-validate',action='store_true');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    poses=[p for p in json.load(open(a.prepared/'poses.json'))['poses'] if p['role']=='train'];assert len(poses)==a.expected_train
    if not a.only_validate:
        jobs=[(a.prepared,a.out,poses,i) for i,p in enumerate(poses) if not (a.out/(p['id']+'-raw.npz')).exists()]
        with ProcessPoolExecutor(max_workers=a.jobs) as pool:list(pool.map(sweep,jobs))
    validate(a.prepared,a.out,poses)
if __name__=='__main__':main()
