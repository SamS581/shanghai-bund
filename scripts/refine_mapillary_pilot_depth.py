"""Local higher-resolution image matching around cross-supported coarse depth.
Refine at 1280x640 and verify against a separately refined neighbor. Gaps remain
missing when no static multiview match exists. Holdout images never enter this.
"""
import argparse,json
from pathlib import Path
import numpy as np,cv2
from scipy.ndimage import distance_transform_edt,median_filter
from concurrent.futures import ProcessPoolExecutor
from prepare_mapillary_pilot import rays,project
from dense_mapillary_pilot import neighbors,remap
W,H=1280,640
def image(p,root):
    id=p['id'];im=cv2.imread(str(root/(id+'-rgb.webp')));im=cv2.resize(im,(W*2,H*2),interpolation=cv2.INTER_AREA)
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32)/255.;mean=cv2.boxFilter(g,-1,(13,13));std=np.sqrt(np.maximum(cv2.boxFilter(g*g,-1,(13,13))-mean*mean,.0001));n=np.clip((g-mean)/np.maximum(std,.025),-3,3)
    lab=cv2.imread(str(root/(id+'-labels.png')),cv2.IMREAD_GRAYSCALE);lab=cv2.resize(lab,(W*2,H*2),interpolation=cv2.INTER_NEAREST)
    dynamic=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((11,11),np.uint8));m=(dynamic==0)&(lab!=10)&(lab!=255);m[int(H*2*.94):]=False
    return g,n,std,m.astype(np.uint8),lab
def refine(arg):
    root,coarse,out,poses,i=arg;cv2.setNumThreads(1)
    C=np.array([p['cameraLocalM'] for p in poses],np.float32);R=np.array([p['rotationCameraToWorld'] for p in poses],np.float32)
    p=poses[i];id=p['id'];ref=image(p,root);js=neighbors(C,i);others=[image(poses[j],root) for j in js]
    q=np.load(coarse/(id+'-dense.npz'));D=q['depth'];valid=q['valid'];dist,ix=distance_transform_edt(~valid,return_indices=True)
    filled=D[tuple(ix)];seed=cv2.resize(filled,(W,H),interpolation=cv2.INTER_NEAREST);area=cv2.resize(np.uint8(dist<=1.5),(W,H),interpolation=cv2.INTER_NEAREST)>0
    u,v=np.meshgrid((np.arange(W,dtype=np.float32)+.5)*2-.5,(np.arange(H,dtype=np.float32)+.5)*2-.5)
    rg,rn,rs,rm,lab=[remap(k,u,v,cv2.INTER_NEAREST if index>=3 else cv2.INTER_LINEAR) for index,k in enumerate(ref)]
    valid=area&(rm>0)&(rs>.012)
    rr=rays(W,H);world=rr@R[i].T;transformed=[(world@R[j],(C[i]-C[j])@R[j]) for j in js]
    offsets=np.linspace(-.18,.18,13,dtype=np.float32);costs=[]
    for t in offsets:
        d=seed*np.exp(t);err=[]
        for (rot,trans),img in zip(transformed,others):
            x,y=project(rot*d[...,None]+trans,W*2,H*2);g,n,s,m,l=img
            mask=(remap(m,x,y,cv2.INTER_NEAREST)>0)&valid
            raw=np.minimum(abs(remap(g,x,y)-rg),.35)*2+.27*np.minimum(abs(remap(n,x,y)-rn),2)
            a=mask.astype(np.float32);cnt=cv2.boxFilter(a,-1,(3,3));cs=cv2.boxFilter(raw*a,-1,(3,3))/np.maximum(cnt,.001)
            err.append(np.where(cnt>.6,cs,3.))
        es=np.sort(np.stack(err),axis=0);costs.append(.45*es[0]+.55*es[1]+.06*es[2])
    costs=np.stack(costs);ix=costs.argmin(0);best=np.take_along_axis(costs,ix[None],0)[0]
    d=seed*np.exp(offsets[ix]);other=np.min(np.where(abs(np.arange(len(offsets))[:,None,None]-ix)>2,costs,10),axis=0)
    ok=valid&(best<.39)&(other-best>.012)&(ix>0)&(ix<len(offsets)-1)
    np.savez_compressed(out/(id+'-fine-raw.npz'),depth=d.astype(np.float32),valid=ok,lab=lab,static=rm>0)
    print('fine',i,id,int(ok.sum()),flush=True)
    return i
def main():
    p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('coarse',type=Path);p.add_argument('out',type=Path);p.add_argument('--jobs',type=int,default=3);p.add_argument('--expected-train',type=int,default=10);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    poses=[q for q in json.load(open(a.prepared/'poses.json'))['poses'] if q['role']=='train'];assert len(poses)==a.expected_train
    jobs=[(a.prepared,a.coarse,a.out,poses,i) for i,p in enumerate(poses) if not (a.out/(p['id']+'-fine-raw.npz')).exists()]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:list(pool.map(refine,jobs))
    raws=[np.load(a.out/(q['id']+'-fine-raw.npz')) for q in poses];C=np.array([p['cameraLocalM'] for p in poses],np.float32);R=np.array([p['rotationCameraToWorld'] for p in poses],np.float32);r=rays(W,H);stats=[]
    for i,(p,q) in enumerate(zip(poses,raws)):
        dep=q['depth'];world=C[i]+(r@R[i].T)*dep[...,None];agree=np.zeros((H,W),np.uint8)
        for j in neighbors(C,i):
            other=raws[j];v=(world-C[j])@R[j];u,y=project(v,W,H);dist=np.linalg.norm(v,axis=-1);d=remap(other['depth'],u,y,cv2.INTER_NEAREST)
            ok=remap(other['valid'].astype(np.uint8),u,y,cv2.INTER_NEAREST)>0;agree+=ok&(abs(d-dist)<np.maximum(.15,.065*dist))
        valid=q['valid']&(agree>=1);_,lab,st,_=cv2.connectedComponentsWithStats(valid.astype(np.uint8));valid=(lab>0)&(st[lab,cv2.CC_STAT_AREA]>=6)
        row={'id':p['id'],'crossSupportedPixels':int(valid.sum()),'nearPixelsUnder20M':int((valid&(dep<20)).sum()),'twoNeighborPixels':int((valid&(agree>=2)).sum())};stats.append(row);print('fine validate',row,flush=True)
        np.savez_compressed(a.out/(p['id']+'-fine.npz'),depth=dep,valid=valid,agree=agree,world=world,lab=q['lab'],static=q['static'])
    (a.out/'metrics.json').write_text(json.dumps({'source':'Mapillary / andreymaznyak CC BY-SA 4.0','resolution':[W,H],'limits':'Log-depth local refinement around earlier cross-validated seeds; independent neighboring refined depth required again. Not surveyed. Whole holdouts excluded.','views':stats},indent=2)+'\n')
if __name__=='__main__':main()
