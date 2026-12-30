"""Alternative manual TRAINING-only annotation of identifiable static physical
panel centers after automatic color mask failed. Same geometric gates, held
photos not inspected or used; automatic rejection retained.
"""
import json,zipfile,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
Z=zipfile.ZipFile('restore/Bund-490m-Prepared-Capture-Checkpoint.zip');P=json.loads(Z.read('poses.json'))['poses'];B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);C=json.load(open('CP1373-west-near-source-camera-private.json'));f=np.array(C['forward']);r=np.array(C['right']);u=np.array(C['up']);W=C['width'];H=C['height'];F=C['focal']
prior=json.load(open('CP1374-west-fixture-training-fit-private.json'));assert not any(q['passTrain']for q in prior['pairs'].values());Q=prior['rules']
# Visible RED upper/lower enclosure centers, lower face at row90 obscured.
# White upper elongated panel and middle larger panel centers (not glare radius).
marks={
86:{'red-top':[293,250],'red-bottom':[295,291]},
87:{'red-top':[253,250],'red-bottom':[256,289],'post-upper':[855,160],'post-middle':[861,187]},
88:{'red-top':[209,248],'red-bottom':[213,289],'post-upper':[704,161],'post-middle':[709,187]},
89:{'red-top':[160,246],'red-bottom':[165,287],'post-upper':[532,160],'post-middle':[537,184]},
90:{'red-top':[126,246],'post-upper':[415,162],'post-middle':[420,188]},
91:{'red-top':[85,246],'red-bottom':[90,286],'post-upper':[297,160],'post-middle':[303,185]}}
assert all(P[i]['role']=='train'for i in marks)
def cam(i):return B@np.asarray(P[i]['cameraLocalM'])
def direction(p):
 x,y=p;d=f+(x+.5-W/2)/F*r+(H/2-y-.5)/F*u;return d/np.linalg.norm(d)
def project(p,i):
 d=np.asarray(p)-cam(i);z=d@f;return np.array([W/2-.5+F*(d@r)/z,H/2-.5-F*(d@u)/z])
fits={}
for n in ['red-top','red-bottom','post-upper','post-middle']:
 obs=[(i,m[n])for i,m in marks.items()if n in m];A=[];D=[]
 for i,p in obs:
  v=direction(p);a=np.eye(3)-np.outer(v,v);A.append(a);D.append(a@cam(i))
 p0=np.linalg.lstsq(np.vstack(A),np.concatenate(D),rcond=None)[0];res=lambda p:np.concatenate([project(p,i)-v for i,v in obs]);fit=least_squares(res,p0,loss='soft_l1',f_scale=2);e=np.linalg.norm(res(fit.x).reshape(-1,2),axis=-1);ds=[float(np.linalg.norm(fit.x-cam(i)))for i,v in obs];fits[n]=dict(pointWorld=fit.x.tolist(),visibleTrainViews=len(obs),medianPx=float(np.median(e)),p90Px=float(np.quantile(e,.9)),distanceRangeM=[min(ds),max(ds)],passTrain=bool(len(obs)>=Q['minTrainViews']and np.median(e)<=Q['maxTrainMedianPx']and np.quantile(e,.9)<=Q['maxTrainP90Px']and max(ds)<=Q['maxFixtureDistanceM']),observations=[dict(row=i,mark=v,projection=project(fit.x,i).tolist(),errorPx=float(err))for(i,v),err in zip(obs,e)])
pairs={}
for n,a,b in [('red','red-top','red-bottom'),('post','post-upper','post-middle')]:
 if not(fits[a]['passTrain']and fits[b]['passTrain']):pairs[n]=dict(passTrain=False,reason='individual fit gate');continue
 p=np.array(fits[a]['pointWorld']);q=np.array(fits[b]['pointWorld']);drift=float(np.linalg.norm((p-q)[:2]));h=float(p[2]-q[2]);ok=drift<=Q['maxVisibleRedVerticalAxisDriftM'if n=='red'else'maxPostPanelAxisDriftM']and (Q['minRedVisibleHeightM']<=h<=Q['maxRedVisibleHeightM']if n=='red'else Q['minPostPanelSeparationM']<=h<=Q['maxPostPanelSeparationM'])
 pairs[n]=dict(horizontalAxisDriftM=drift,visibleVerticalSeparationM=h,passTrain=bool(ok))
out=dict(rules=Q,heldRows=prior['heldRows'],trainingMarks=marks,landmarkFits=fits,pairs=pairs,automaticFitRejected=True,limits='Manual distinct physical training panel landmark centers, automatic color fit retained as rejection. No held access, fixture mounting, functional system, signage, illumination or base inference.')
Path('CP1374-west-fixture-manual-training-fit-private.json').write_text(json.dumps(out,indent=2));print('fits',[(n,q['visibleTrainViews'],q['medianPx'],q['p90Px'],q['distanceRangeM'],q['passTrain'])for n,q in fits.items()]);print('pairs',pairs)
