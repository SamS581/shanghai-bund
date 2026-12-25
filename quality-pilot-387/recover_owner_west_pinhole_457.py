"""Recover exact undistorted pinhole model from earlier owner-authorized
world-position + UV data. This is coordinate interchange, not a new
real-world survey. Fit source and validation cameras separately; only
the two earlier source roles may feed the material.
Private derivatives/poses stay local; public repo gets code and aggregates."""
import json,struct,numpy as np
from scipy.linalg import rq
from pathlib import Path
from PIL import Image
root=Path('release382/Full-scene');m=json.load(open(root/'scene-manifest.json'))['ownerWestDay'];p=Path('quality-pilot-387/private-west-day-sources-457');p.mkdir(exist_ok=True);src=[];checked=[];agg=[]
for i,q in enumerate(m['rows']):
 buf=(root/q['meshFile']).read_bytes();N,I=struct.unpack_from('<II',buf);assert len(buf)==8+20*N+4*I
 X=np.frombuffer(buf,dtype='<f4',count=3*N,offset=8).reshape(-1,3).astype('f8')+np.asarray(m['origin'])
 UV=np.frombuffer(buf,dtype='<f4',count=2*N,offset=8+12*N).reshape(-1,2).astype('f8').copy();UV[:,1]=1-UV[:,1];C=np.asarray(q['cameraWorldM']);D=X-C;D/=np.linalg.norm(D,axis=1,keepdims=True)
 rng=np.random.default_rng(457+i);idx=rng.permutation(N);tr=idx[:int(.8*N)];te=idx[int(.8*N):];u,v=UV[tr].T;v3=D[tr];z=np.zeros_like(v3);A=np.concatenate([np.hstack([v3,z,-u[:,None]*v3]),np.hstack([z,v3,-v[:,None]*v3])],axis=0)
 _,_,T=np.linalg.svd(A,full_matrices=False);P=T[-1].reshape(3,3)
 if np.linalg.det(P)<0:P=-P
 K,R=rq(P);S=np.diag(np.where(np.diag(K)>=0,1.,-1.));K=K@S;R=S@R;K/=K[2,2];assert np.linalg.det(R)>.999 and abs(K[0,1])<.0005
 uv=(D[te]@R.T)@K.T;uv=uv[:,:2]/uv[:,2:]
 im=Image.open(root/q['colorFile']).convert('RGBA');w,h=im.size;err=np.linalg.norm((uv-UV[te])*[w,h],axis=1);assert np.median(err)<.02 and np.max(err)<.2
 arr=np.asarray(im).copy();arr[arr[...,3]==0,:3]=0;key=f'owner-west-day-{i:02d}';f=p/(key+'.png');Image.fromarray(arr).save(f,compress_level=4)
 record={'key':key,'mode':'day','role':q['role'],'sourceFile':str(f),'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'intrinsicsNormalized':[float(K[0,0]),float(K[1,1]),float(K[0,2]),float(K[1,2])],'imageSize':[w,h],'source':'Private owner-authorized previously reconstructed, masked architectural photo','actualBuildingPixels':int((arr[...,3]>127).sum())}
 if q['role']=='source':src.append(record)
 else:checked.append(record)
 agg.append({'role':q['role'],'fitVertices':len(tr),'reservedVertices':len(te),'reservedMedianReprojectionPx':float(np.median(err)),'reservedMaxReprojectionPx':float(np.max(err)),'maskedBuildingPixels':record['actualBuildingPixels']})
assert len(src)==2 and len(checked)==2
(p/'manifest.json').write_text(json.dumps({'sources':src,'limits':'Two private source images only; private pose and photo derivatives must not be published.'},indent=2));(p/'holdout.json').write_text(json.dumps({'sources':checked,'limits':'Two actual independent color validation images, not used by projection.'},indent=2))
rep={'trainSourceViews':len(src),'colorValidationViews':len(checked),'sourceMaskedPixels':sum(q['actualBuildingPixels'] for q in src),'cameraInterchange':agg,'limits':'Exact world/UV interchange checked on reserved vertices, not independent accuracy of original world registration.'};(p/'aggregate-report.json').write_text(json.dumps(rep,indent=2));print(rep)
