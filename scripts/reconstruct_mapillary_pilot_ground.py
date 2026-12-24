"""Estimate a shared static ground plane and photographically fuse 10 training
panoramas; reserve three complete views exclusively for image-space evaluation.
No held-out color, depth or points are used in fitting or atlas creation.
"""
import argparse,json,math
from pathlib import Path
import numpy as np,cv2
from scipy.optimize import least_squares
from prepare_mapillary_pilot import project,rays
from PIL import Image
B=(-8.,-64.,20.,-20.);STEP=.035
def remap(src,x,y,mode=cv2.INTER_LINEAR):return cv2.remap(src,x,y,mode,borderMode=cv2.BORDER_WRAP)
def worldgrid():
    x0,z0,x1,z1=B;x,z=np.meshgrid(np.arange(x0,x1,STEP,dtype=np.float32),np.arange(z0,z1,STEP,dtype=np.float32))
    return x,z
def ground_mask(lab):
    # Segmentation mistakes are possible; require mutual image agreement later.
    m=np.uint8((lab==0)|(lab==1)|(lab==9))
    m=cv2.erode(m,np.ones((7,7),np.uint8))
    return m
def load(root,p):
    id=p['id'];rgb=cv2.cvtColor(cv2.imread(str(root/(id+'-rgb.webp'))),cv2.COLOR_BGR2RGB)
    lab=cv2.imread(str(root/(id+'-labels.png')),cv2.IMREAD_GRAYSCALE)
    return rgb,lab,ground_mask(lab)
def rectified(root,p,X,Z,plane):
    rgb,lab,mask=load(root,p);C=np.array(p['cameraLocalM'],np.float32);R=np.array(p['rotationCameraToWorld'],np.float32)
    Y=(plane[0]*X+plane[1]*Z+plane[2]).astype(np.float32);P=np.stack([X,Y,Z],axis=-1);V=P-C;D=np.linalg.norm(V,axis=-1)
    uv=project(V@R,rgb.shape[1],rgb.shape[0]);px,py=project(V@R,lab.shape[1],lab.shape[0])
    color=remap(rgb,*uv);m=remap(mask,px,py,cv2.INTER_NEAREST)>0
    m&=(D<16)&(D>1.25)&((C[1]-Y)/np.maximum(D,.1)>.11)&(py<lab.shape[0]*.935)
    return color,m,D,uv,C,R
def triangulate(C1,C2,r1,r2):
    M1=np.eye(3)-r1[...,None]*r1[:,None,:];M2=np.eye(3)-r2[...,None]*r2[:,None,:]
    M=M1+M2;b=M1@C1+M2@C2;good=np.linalg.cond(M)<3e5
    P=np.full((len(r1),3),np.nan);P[good]=np.linalg.solve(M[good],b[good,...,None])[...,0]
    v1=P-C1;v2=P-C2;d1=np.linalg.norm(v1,axis=-1);d2=np.linalg.norm(v2,axis=-1)
    e1=np.arccos(np.clip((v1*r1).sum(-1)/d1,-1,1));e2=np.arccos(np.clip((v2*r2).sum(-1)/d2,-1,1))
    return P,good&(d1<20)&(d2<20)&((v1*r1).sum(-1)>0)&((v2*r2).sum(-1)>0)&(np.maximum(e1,e2)<.004)
def fit(root,poses,X,Z,initial):
    sift=cv2.SIFT_create(nfeatures=7000,contrastThreshold=.007);features=[]
    for p in poses:
        color,m,D,uv,C,R=rectified(root,p,X,Z,[0,0,initial]);gray=cv2.cvtColor(color,cv2.COLOR_RGB2GRAY)
        k,ds=sift.detectAndCompute(gray,(m*255).astype(np.uint8));xy=np.array([q.pt for q in k],np.float32)
        # Rectified point positions represent initial-plane intersections. The
        # corresponding original direction is exact given the frozen pose.
        P=np.column_stack([B[0]+xy[:,0]*STEP,np.full(len(xy),initial),B[1]+xy[:,1]*STEP]);ray=P-C;ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
        features.append((xy,ds,ray,C))
    bf=cv2.BFMatcher();points=[];pair_stats=[]
    for i in range(len(poses)-1):
        for j in ([i+1,i+2] if i+2<len(poses) else [i+1]):
            xy,ds,r,C=features[i];xx,dd,s,D=features[j]
            if ds is None or dd is None:continue
            f={m.queryIdx:m.trainIdx for m,n in bf.knnMatch(ds,dd,k=2) if m.distance<.73*n.distance}
            rev={m.queryIdx:m.trainIdx for m,n in bf.knnMatch(dd,ds,k=2) if m.distance<.73*n.distance}
            pairs=[(k,l) for k,l in f.items() if rev.get(l)==k and np.linalg.norm(xy[k]-xx[l])*STEP<1.3]
            if len(pairs)<4:continue
            ii,jj=np.array(pairs).T;P,good=triangulate(C,D,r[ii],s[jj]);good&=(P[:,1]>initial-.8)&(P[:,1]<initial+.8)
            ps=P[good];points.extend(ps.tolist());pair_stats.append({'pair':[poses[i]['id'],poses[j]['id']],'accepted':len(ps)})
    points=np.array(points);assert len(points)>50
    # Randomly held-out matched ground features (not independent captures).
    rng=np.random.default_rng(2026);ix=rng.permutation(len(points));test=points[ix[:len(ix)//5]];train=points[ix[len(ix)//5:]]
    def res(q,pp):return pp[:,1]-(q[0]*pp[:,0]+q[1]*pp[:,2]+q[2])
    fit=least_squares(lambda q:res(q,train),[0,0,initial],loss='soft_l1',f_scale=.06,bounds=([-.12,-.12,initial-3],[.12,.12,initial+3])).x
    return fit,{'points':len(points),'trainingPoints':len(train),'matchedFeatureHoldout':len(test),'heldoutMedianResidualM':float(np.median(abs(res(fit,test)))),'heldoutP90ResidualM':float(np.quantile(abs(res(fit,test)),.9)), 'pairs':pair_stats}
def atlas(root,poses,X,Z,plane):
    colors=[];masks=[];dist=[]
    for p in poses:
        c,m,d,*_=rectified(root,p,X,Z,plane);colors.append(c);masks.append(m);dist.append(d)
    colors=np.stack(colors);masks=np.stack(masks);dist=np.stack(dist)
    # Pick the closest *mutually supported* photograph. Blend only very similar
    # colors to avoid smearing real texture. Any unmatched area stays transparent.
    n=len(poses);support=np.zeros(masks.shape,np.uint8)
    for i in range(n):
        for j in range(i+1,n):
            diff=np.max(abs(colors[i].astype(np.int16)-colors[j].astype(np.int16)),axis=-1)
            good=masks[i]&masks[j]&(diff<35)
            support[i]+=good;support[j]+=good
    valid=(support>=1)&masks
    scores=np.where(valid,dist/(1+.2*support),1e9);idx=scores.argmin(0)
    C=np.take_along_axis(colors,idx[None,...,None],axis=0)[0]
    num=np.zeros_like(C,dtype=np.float32);den=np.zeros(C.shape[:2],np.float32)
    for i in range(n):
        diff=np.max(abs(colors[i].astype(np.int16)-C.astype(np.int16)),axis=-1)
        w=np.where(valid[i]&(diff<27),1/np.maximum(dist[i],1)**1.8,0).astype(np.float32)
        den+=w;num+=w[...,None]*colors[i]
    rgb=np.divide(num,den[...,None],out=np.zeros_like(num),where=den[...,None]>0).astype(np.uint8);alpha=(den>0).astype(np.uint8)*255
    return np.dstack([rgb,alpha]),valid.sum(0),colors,masks
def eval_holdout(root,held,train,X,Z,plane,atlas_rgba):
    report=[]
    for p in held:
        rgb,lab,mask=load(root,p);rgb=cv2.resize(rgb,(2048,1024),interpolation=cv2.INTER_AREA)
        C=np.array(p['cameraLocalM']);R=np.array(p['rotationCameraToWorld']);world=rays(2048,1024)@R.T
        den=world[...,1]-plane[0]*world[...,0]-plane[1]*world[...,2]
        dg=(plane[0]*C[0]+plane[1]*C[2]+plane[2]-C[1])/np.where(abs(den)>1e-7,den,1e-7)
        P=C+world*dg[...,None];u=((P[...,0]-B[0])/STEP).astype(np.float32);v=((P[...,2]-B[1])/STEP).astype(np.float32)
        bounds=(u>=0)&(u<X.shape[1]-1)&(v>=0)&(v<X.shape[0]-1)
        valid=mask.astype(bool)&bounds&(dg>1.4)&(dg<12)&(world[...,1]<-.15)
        candidate=remap(atlas_rgba,u,v);supported=candidate[...,3]>240
        near=min(train,key=lambda q:np.linalg.norm(np.array(q['cameraLocalM'])-C));rgb2,lab2,mask2=load(root,near)
        Q=(P-np.array(near['cameraLocalM']))@np.array(near['rotationCameraToWorld'])
        mx,my=project(Q,rgb2.shape[1],rgb2.shape[0]);baseline=remap(rgb2,mx,my)
        bx,by=project(Q,mask2.shape[1],mask2.shape[0]);base_valid=remap(mask2,bx,by,cv2.INTER_NEAREST)>0
        common=valid&supported&base_valid
        err=np.mean(abs(candidate[...,:3].astype(np.float32)-rgb),axis=-1)/255
        e0=np.mean(abs(baseline.astype(np.float32)-rgb),axis=-1)/255
        report.append({'id':p['id'],'groundEvalPixels':int(valid.sum()),'candidateSupportedPixels':int((valid&supported).sum()),'commonPixels':int(common.sum()),'candidateMedianAbsRGB':float(np.median(err[common])) if common.any() else None,'nearestPlaneMedianAbsRGB':float(np.median(e0[common])) if common.any() else None})
    return report
def main():
    global B,STEP
    p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('out',type=Path);p.add_argument('--initial-height',type=float,default=-2.0);p.add_argument('--bounds',type=float,nargs=4,default=B);p.add_argument('--texel',type=float,default=STEP);p.add_argument('--expected-train',type=int,default=10);p.add_argument('--expected-holdout',type=int,default=3);a=p.parse_args();B=tuple(a.bounds);STEP=a.texel;a.out.mkdir(exist_ok=True,parents=True);cv2.setNumThreads(2)
    poses=json.load(open(a.prepared/'poses.json'))['poses'];train=[q for q in poses if q['role']=='train'];held=[q for q in poses if q['role']=='holdout'];assert len(train)==a.expected_train and len(held)==a.expected_holdout
    X,Z=worldgrid();plane,stat=fit(a.prepared,train,X,Z,a.initial_height);print('plane',plane,stat,flush=True)
    rgba,support,*_=atlas(a.prepared,train,X,Z,plane)
    Image.fromarray(rgba).save(a.out/'ground.webp',lossless=False,quality=94,method=6)
    Image.fromarray(np.uint8(np.clip(support/len(train)*255,0,255))).save(a.out/'ground-support.png')
    score=eval_holdout(a.prepared,held,train,X,Z,plane,rgba)
    report={'source':'Mapillary / andreymaznyak, CC BY-SA 4.0','planeYXZ':plane.tolist(),'boundsXZ':[B[0],B[1],float(B[0]+X.shape[1]*STEP),float(B[1]+X.shape[0]*STEP)],'texelM':STEP,'dimensions':[X.shape[1],X.shape[0]],'initialHeightM':a.initial_height,'fit':stat,'observedAreaM2':float((rgba[...,3]>0).sum()*STEP*STEP),'threeSourceAreaM2':float((support>=3).sum()*STEP*STEP),'heldoutGroundAppearance':score,'limits':'Common plane is fitted from matching ground features; absolute height not surveyed. Texture requires agreement in at least two training views, holes remain transparent. Appearance scores at whole withheld cameras; shared provider pose prior.'}
    (a.out/'ground.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
