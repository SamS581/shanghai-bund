"""Train a small native-photo handrail-profile detector, using only the
manually traced training-photo rail segments from CP336. The classifier
looks for the real dark/bright metal profile in multi-scale physical
vertical samples. No source from held-out photographs is used to fit."""
import ast,json
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.base import clone
import joblib
cv2.setNumThreads(1)
root=Path('near-rail-pier2-334');V=json.load(open(root/'views.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};route=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'));out=Path('native-rail-evidence-339');out.mkdir(exist_ok=True)
src=ast.parse(Path('fit_rail_curve_335.py').read_text());traces=next(ast.literal_eval(x.value) for x in src.body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='traces' for t in x.targets))
offsets=np.array([-.30,-.22,-.15,-.10,-.065,-.035,0,.035,.065,.10,.15,.22,.30],dtype='f4')
def ground(x,z):
 a,b,c=route['ground']['planeYXZ'];y=a*x+b*z+c
 for band in route['ground'].get('planeBands',[]):
  a,b,c=band['planeYXZ'];l,h=band['blendZ'];t=np.clip((z-l)/(h-l),0,1);w=t*t*(3-2*t);y=y*(1-w)+(a*x+b*z+c)*w
 return y
def pano_uv(P,q,w,h):
 C=np.array(q['cameraLocalM']);Q=np.array(q['rotationCameraToWorld']);a=(P-C)@Q;norm=np.linalg.norm(a,axis=-1)
 u=(np.arctan2(a[...,0],-a[...,2])%(2*np.pi))*w/(2*np.pi)-.5;v=(.5-np.arcsin(np.clip(a[...,1]/norm,-1,1))/np.pi)*h-.5
 return u.astype('f4'),v.astype('f4')
def load_photo(q,labels=True):
 with Image.open(Path('full-originals')/(q['id']+'.jpg')) as im:I=np.asarray(im.convert('RGB'))
 lab=None
 if labels:
  lab=np.asarray(Image.open(Path('capture')/q['role']/(q['id']+'-labels.png')))
 return I,lab
def remap(I,u,v):
 shape=u.shape;U=u.ravel();V=v.ravel();parts=[]
 for k in range(0,len(U),16000):
  q=cv2.remap(I,U[k:k+16000].reshape(-1,1),V[k:k+16000].reshape(-1,1),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
  parts.append(q.reshape((-1,I.shape[2])))
 return np.concatenate(parts).reshape(shape+(I.shape[2],)).astype('f4')/255
def features(P,q,I,lab):
 # P shape Nx3. Physical-height sample profile stays consistent with range.
 H,W=I.shape[:2];pp=P[:,None,:]+np.stack([offsets*0,offsets,offsets*0],-1)[None,:,:];u,v=pano_uv(pp,q,W,H);col=remap(I,u,v);gray=col@np.array([.2126,.7152,.0722],'f4')
 local=np.median(gray,axis=1,keepdims=True);scale=np.maximum(np.std(gray,axis=1,keepdims=True),.025);norm=(gray-local)/scale
 chroma=col[:,:,0]-col[:,:,2];dif=np.diff(gray,axis=1);X=np.column_stack([gray,norm,dif,gray[:,6]-gray[:,[0,1,2,3,4,8,9,10,11,12]].T if False else gray[:,6:7]-gray,local,scale,chroma[:,[1,3,6,9,11]],col[:,6,:]])
 # Exclude obvious people, vehicles and uncertain captures at course labels.
 # Semantic fence is a weak auxiliary input; raw profile is the main evidence.
 if lab is None:valid=np.ones(len(P),bool);fence=np.zeros(len(P),'f4')
 else:
  h,w=lab.shape;uu,vv=pano_uv(P,q,w,h);ix=np.rint(uu).astype(int)%w;iy=np.clip(np.rint(vv).astype(int),0,h-1);dyn=cv2.dilate(np.uint8((lab>=11)&(lab<=18)),np.ones((5,5),'u1'))>0;valid=~dyn[iy,ix];fence=(lab[iy,ix]==4).astype('f4')
 return np.column_stack([X,fence]),valid
def world_trace_points(i):
 q=V[i];fx,fy,cx,cy=q['intrinsics'];C=np.array(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);xy=[]
 for seg in traces[i]:
  for u,v in zip(seg,seg[1:]):xy.extend(np.linspace(u,v,max(2,int(np.linalg.norm(np.array(v)-u)/5))))
 xy=np.array(xy);d=np.column_stack([(xy[:,0]-cx)/fx,(xy[:,1]-cy)/fy,np.ones(len(xy))])@R
 # This localized training span shares final fitted plane.
 a,b,c=route['ground']['planeBands'][-1]['planeYXZ'];hh=json.load(open('rail-curve-335/curve.json'))['heightM'];t=(a*C[0]+b*C[2]+c+hh-C[1])/(d[:,1]-a*d[:,0]-b*d[:,2]);return C+t[:,None]*d
def main():
 data=[];labels=[];group=[];rng=np.random.default_rng(134)
 for i in range(len(V)):
  q=poses[V[i]['photoId']];assert q['role']=='train';I,lab=load_photo(q);P=world_trace_points(i);pos=np.repeat(P,3,axis=0);pos[:,1]+=np.tile([-.012,0,.012],len(P))
  neg=[];H,W=I.shape[:2];u0,v0=pano_uv(P,q,W,H)
  for dx,dy in [(0,-.15),(0,.15),(0,-.30),(0,.30),(-.30,0),(.30,0),(-.65,0),(.65,0),(-1.0,.05),(1.0,.05)]:
   N=P+[dx,dy,0.];u,v=pano_uv(N,q,W,H);keep=np.hypot((u-u0+W/2)%W-W/2,v-v0)>4.;neg.append(N[keep])
  neg=np.concatenate(neg);X,valid=features(np.concatenate([pos,neg]),q,I,lab);Y=np.r_[np.ones(len(pos),'u1'),np.zeros(len(neg),'u1')];X=X[valid];Y=Y[valid];data.append(X);labels.append(Y);group.append(np.full(len(Y),i));print('view',i,'pos',int(Y.sum()),'neg',int((Y==0).sum()),flush=True)
 X=np.concatenate(data);y=np.concatenate(labels);g=np.concatenate(group)
 mdl=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.075,l2_regularization=.8,random_state=17)
 def weight(y):return np.where(y==1,.5/max(1,y.sum()),.5/max(1,(y==0).sum()))*len(y)
 oof=[]
 for i in range(len(V)):
  fit=g!=i;test=~fit;m=clone(mdl).fit(X[fit],y[fit],sample_weight=weight(y[fit]));p=m.predict_proba(X[test])[:,1]
  oof.append({'trainViewExcluded':i,'samples':int(test.sum()),'ROC_AUC':float(roc_auc_score(y[test],p)),'averagePrecision':float(average_precision_score(y[test],p))})
 mdl.fit(X,y,sample_weight=weight(y));joblib.dump(mdl,out/'detector.joblib');np.savez_compressed(out/'training-features.npz',X=X,y=y,group=g)
 report={'trainingViews':len(V),'positiveSamples':int(y.sum()),'negativeSamples':int((y==0).sum()),'featureCount':X.shape[1],'leaveOneTrainingViewOut':oof,'meanHeldTrainingViewAUC':float(np.mean([x['ROC_AUC'] for x in oof])),'limits':'Classifier trained only on manually traced top rail from seven public training panoramas and displaced negatives. Held-training-view checks are not whole-photo evaluation. Requires actual independent geometric validation before use.'};(out/'report.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':main()
