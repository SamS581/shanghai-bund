"""Undistort calibrated perspective day/night capture and triangulate training-only tracks.
Provider poses are an external shared prior; their agreement with provider GPS is not independent.
Provider SfM point records are deliberately NOT used for seeds (could include withheld images).
"""
import argparse,json,math,struct,zlib,hashlib,itertools
from pathlib import Path
import numpy as np,cv2,onnxruntime as ort
from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from augment_photoreal_seeds import write_cloud
def ecef(lon,lat,h=0):
    lon,lat=np.radians([lon,lat]);a=6378137.;e2=.00669437999014;N=a/np.sqrt(1-e2*np.sin(lat)**2)
    return np.array([(N+h)*np.cos(lat)*np.cos(lon),(N+h)*np.cos(lat)*np.sin(lon),(N*(1-e2)+h)*np.sin(lat)])
def enu(lon,lat):
    lon,lat=np.radians([lon,lat]);s,c=np.sin(lon),np.cos(lon);t,u=np.sin(lat),np.cos(lat)
    return np.array([[-s,c,0],[-t*c,-t*s,u],[u*c,u*s,t]])
def segment(im,sess):
    x=cv2.resize(im,(1024,512),interpolation=cv2.INTER_AREA)
    inp=((x.astype(np.float32)/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)).transpose(2,0,1)[None]
    out=sess.run(None,{sess.get_inputs()[0].name:inp})[0][0];lab=cv2.resize(out.argmax(0).astype('uint8'),(im.shape[1],im.shape[0]),interpolation=cv2.INTER_NEAREST)
    dyn=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((13,13),np.uint8))
    return lab,dyn==0
def run(source,output,seq,sess,width):
    role=seq['lighting'];root=output/role;folder=source/role;rows=seq['rows']
    cluster=json.loads(zlib.decompress(next(folder.glob('*.cluster')).read_bytes()))[0];ref=cluster['reference_lla'];shots=cluster['shots']
    O=ecef(121.48613,31.2397);E=enu(121.48613,31.2397);T=np.array([[1,0,0],[0,0,1],[0,-1,0]])
    off=E@(ecef(ref['longitude'],ref['latitude'],ref['altitude'])-O);frame=E@enu(ref['longitude'],ref['latitude']).T
    V=[];geo=[];comp=[];features={};imgdata={};train_ids=set()
    H=int(width*3/4);F=None;feat_w=1024;feat_h=768
    sift=cv2.SIFT_create(nfeatures=5500,contrastThreshold=.015)
    for row in rows:
        id=row['id'];shot=min(shots.values(),key=lambda q:abs(q['capture_time']-row['captured_at']/1000));assert abs(shot['capture_time']-row['captured_at']/1000)<.11 and shot['orientation']==1
        R=Rotation.from_rotvec(shot['rotation']).as_matrix();C=T@(frame@(-R.T@np.array(shot['translation']))+off);M=R@frame.T@T.T
        heading=np.degrees(np.arctan2((M.T[:,2])[0],-(M.T[:,2])[2]))%360
        comp.append(abs((heading-row['computed_compass_angle']+180)%360-180));g=T@E@(ecef(*row['computed_geometry']['coordinates'])-O);geo.append(np.linalg.norm((C-g)[[0,2]]))
        camera=cluster['cameras'][shot['camera']];f=camera['focal']*width
        if F is None:F=f
        assert abs(f-F)<1e-6
        K=np.array([[f,0,width/2-.5],[0,f,H/2-.5],[0,0,1.]])
        raw=np.array(Image.open(folder/(id+'.jpg')).convert('RGB'));assert raw.shape[:2]==(3024,4032)
        im=cv2.resize(raw,(width,H),interpolation=cv2.INTER_AREA);D=np.array([camera['k1'],camera['k2'],0.,0.,0.])
        mx,my=cv2.initUndistortRectifyMap(K,D,None,K,(width,H),cv2.CV_32FC1);im=cv2.remap(im,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        lab,static=segment(im,sess);static&=(mx>=0)&(mx<width-1)&(my>=0)&(my<H-1)
        part=root/row['role'];(part/'images').mkdir(parents=True,exist_ok=True);(part/'masks').mkdir(exist_ok=True)
        name=id+'.jpg';Image.fromarray(im).save(part/'images'/name,quality=94,subsampling=0);Image.fromarray(static.astype('uint8')*255).save(part/'masks'/(name+'.png'))
        v={'photoId':id,'role':row['role'],'name':name,'cameraWorldM':C.tolist(),'heading':float(heading),'pitch':float(np.degrees(np.arcsin(M.T[1,2]))),'maskPixels':int(static.sum())};V.append((v,C,M,K))
        if row['role']=='train':
            train_ids.add(id);small=cv2.resize(im,(feat_w,feat_h),interpolation=cv2.INTER_AREA);mask=cv2.resize(np.uint8(static & (lab!=10))*255,(feat_w,feat_h),interpolation=cv2.INTER_NEAREST)
            kp,de=sift.detectAndCompute(cv2.cvtColor(small,cv2.COLOR_RGB2GRAY),mask);xy=np.float32([p.pt for p in kp]);features[id]=(xy,de);imgdata[id]=small
        print(role,row['role'],id,'static',int(static.sum()),flush=True)
    train=[v for v in V if v[0]['role']=='train'];held=[v for v in V if v[0]['role']=='holdout'];assert train_ids.isdisjoint({v[0]['photoId'] for v in held})
    origin=np.median([v[1] for v in train],axis=0);kf=F*feat_w/width;Kf=np.array([[kf,0,feat_w/2-.5],[0,kf,feat_h/2-.5],[0,0,1.]])
    P={q[0]['photoId']:Kf@np.column_stack([q[2],-q[2]@(q[1]-origin)]) for q in train}
    cameras={q[0]['photoId']:q for q in train};bf=cv2.BFMatcher();edges=[];pairs=[]
    for a,b in itertools.combinations(train,2):
        ia,ib=a[0]['photoId'],b[0]['photoId'];baseline=np.linalg.norm(a[1]-b[1]);dot=np.dot(a[2][2],b[2][2])
        if baseline<.25 or dot<.25:continue
        xy1,d1=features[ia];xy2,d2=features[ib]
        if d1 is None or d2 is None or len(d1)<2 or len(d2)<2:continue
        def good(x,y):
            return {m.queryIdx:m.trainIdx for pair in bf.knnMatch(x,y,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.76*n.distance}
        ab=good(d1,d2);ba=good(d2,d1);match=np.array([(i,j) for i,j in ab.items() if ba.get(j)==i],dtype=int)
        if len(match)<10:continue
        A=xy1[match[:,0]];B=xy2[match[:,1]]
        X=cv2.triangulatePoints(P[ia],P[ib],A.T,B.T).T;X=X[:,:3]/X[:,3,None];Q=np.column_stack([X,np.ones(len(X))])
        v1=Q@P[ia].T;v2=Q@P[ib].T;e1=np.linalg.norm(v1[:,:2]/v1[:,2,None]-A,axis=1);e2=np.linalg.norm(v2[:,:2]/v2[:,2,None]-B,axis=1)
        r1=X-(a[1]-origin);r2=X-(b[1]-origin);d1n=np.linalg.norm(r1,axis=1);d2n=np.linalg.norm(r2,axis=1);cos=np.sum(r1*r2,axis=1)/np.maximum(d1n*d2n,1e-9)
        goodmask=(v1[:,2]>.3)&(v2[:,2]>.3)&(np.maximum(e1,e2)<3)&(np.minimum(d1n,d2n)<150)&(cos<np.cos(np.deg2rad(.4)))&np.isfinite(X).all(1)
        ok=match[goodmask];pairs.append({'a':ia,'b':ib,'matches':len(match),'accepted':len(ok)})
        edges.extend([(ia,int(i),ib,int(j)) for i,j in ok])
    # Build multiview tracks without admitting two different features from one image.
    parent={};groups={}
    def find(x):
        if x not in parent:parent[x]=x;groups[x]={x[0]:x[1]};return x
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for ia,i,ib,j in edges:
        x,y=find((ia,i)),find((ib,j))
        if x==y:continue
        if set(groups[x])&set(groups[y]):continue
        if len(groups[x])<len(groups[y]):x,y=y,x
        parent[y]=x;groups[x].update(groups.pop(y))
    xyz=[];rgb=[];support=[];resid=[]
    for track in groups.values():
        if len(track)<2:continue
        A=[]
        for id,i in track.items():
            u,v=features[id][0][i];p=P[id];A.extend([u*p[2]-p[0],v*p[2]-p[1]])
        _,_,vt=np.linalg.svd(A,full_matrices=False);X=vt[-1,:3]/vt[-1,3]
        if not np.isfinite(X).all():continue
        errs=[];colors=[];cent=[]
        for id,i in track.items():
            u,v=features[id][0][i];q=P[id]@np.r_[X,1]
            err=np.linalg.norm(q[:2]/q[2]-[u,v]) if q[2]>0 else 100
            if err<3:
                errs.append(err);colors.append(imgdata[id][int(np.clip(round(v),0,feat_h-1)),int(np.clip(round(u),0,feat_w-1))]);cent.append(cameras[id][1]-origin)
        if len(errs)<2 or np.median(errs)>1.8 or np.min(np.linalg.norm(np.array(cent)-X,axis=1))>150:continue
        xyz.append(X);rgb.append(np.median(colors,axis=0));support.append(len(errs));resid.append(np.median(errs))
    xyz=np.array(xyz,np.float32).reshape(-1,3);rgb=np.uint8(np.array(rgb).round()).reshape(-1,3)
    assert len(xyz)>20,(role,len(xyz))
    views=[]
    for v,C,M,K in V:
        q=Rotation.from_matrix(M).as_quat();v['quatWXYZ']=[q[3],*q[:3]];v['translation']=(-M@(C-origin)).tolist();views.append(v)
    for split in ['train','holdout']:
        sp=root/split/'sparse/0';sp.mkdir(parents=True,exist_ok=True);vv=[v for v in views if v['role']==split]
        (sp/'cameras.txt').write_text(f'1 PINHOLE {width} {H} {F:.10f} {F:.10f} {width/2-.5:.10f} {H/2-.5:.10f}\n')
        with (sp/'cameras.bin').open('wb') as f:f.write(struct.pack('<QiiQQdddd',1,1,1,width,H,F,F,width/2-.5,H/2-.5))
        with (sp/'images.bin').open('wb') as f:
            f.write(struct.pack('<Q',len(vv)))
            for i,v in enumerate(vv):f.write(struct.pack('<i7di',i+1,*v['quatWXYZ'],*v['translation'],1));f.write(v['name'].encode()+b'\0');f.write(struct.pack('<Q',0))
        write_cloud(sp,xyz,rgb)
        # Brush-compatible exact stems; retain the original convention for CPU validation in separate datasets.
        for p in (root/split/'masks').glob('*.jpg.png'):p.rename(p.with_name(p.name.replace('.jpg.png','.png')))
    report={'source':'filipb / Mapillary CC BY-SA 4.0','lighting':role,'sequence':seq['sequence'],'worldOriginM':origin.tolist(),
      'size':[width,H],'views':views,'trainingViews':len(train),'holdoutViews':len(held),'trainingPanoramas':len(train),'holdoutPanoramas':len(held),
      'seedPoints':len(xyz),'threeOrMoreViewTracks':int(np.sum(np.array(support)>=3)),'medianReprojectionPx':float(np.median(resid)),
      'providerGPSAgreementMedianM':float(np.median(geo)),'providerHeadingAgreementMedianDeg':float(np.median(comp)),
      'spanM':float(np.max(np.linalg.norm(np.array([v[1] for v in V])[:,None,:]-np.array([v[1] for v in V])[None,:,:],axis=-1))),
      'pairMatches':pairs,'limits':'Training-only feature tracks with provider shared pose prior; no holdout RGB used for triangulation, no provider points used. Absolute vertical alignment and cross-time geometry remain unverified.'}
    (root/'manifest.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ['views','pairMatches']},flush=True)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);ap.add_argument('model',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--width',type=int,default=1536);a=ap.parse_args()
    cv2.setNumThreads(2);opts=ort.SessionOptions();opts.intra_op_num_threads=3;sess=ort.InferenceSession(str(a.model),opts,providers=['CPUExecutionProvider'])
    for seq in json.load(open(a.source/'manifest.json'))['sequences']:run(a.source,a.output,seq,sess,a.width)
if __name__=='__main__':main()
