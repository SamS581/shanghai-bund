import crop_context as cc
from crop_context import *
from scipy.optimize import least_squares
cc.F=720
target=[191.5,-4.1,518.]
# Intensity-profile ridge peaks measured at fixed clear section of tread; first visible upper edge.
obs={60:(705.,[248.75,258.50,267.50,276.25]),61:(663.,[254.50,262.75,270.75,279.00,287.00,295.75,304.75]),62:(614.5,[265.25,272.5,279.,286.,292.75,299.75,307.,314.5,321.75,329.5,337.25]),63:(564.5,[285.75,291.25,296.75,302.,307.5,313.,318.5,324.25,330.]),64:(564.5,[299.,303.75,309.,314.,318.75,323.25,328.25])}
prior=json.load(open(P/'signal-tower-landward-stair-prototype-1571/report.json'));origin=np.array(prior['frameOriginXYZ']);axis=np.array(prior['longitudinalDirectionXZ']);ang0=np.arctan2(axis[1],axis[0])
# Parametric line model through all step nosings. Width and lower tread count are NOT inferred.
# Fix transverse offset from prior frame center because an infinite step line cannot constrain it.
def endpoints(p,k):
 s,y,run,rise,t=p;d=np.array([np.cos(t),0,np.sin(t)]);n=np.array([-np.sin(t),0,np.cos(t)]);q=origin+d*(s+run*k)+n*2.385;q[1]=y-rise*k
 return q-2*n,q+2*n
def predict(i,p,k,x):
 a,b=endpoints(p,k);qa,qb=project(C[i],a,target),project(C[i],b,target);return qa[1]+(x-qa[0])*(qb[1]-qa[1])/(qb[0]-qa[0])
def residual(p,train):
 return np.array([predict(i,p,k,x)-y for i in train for k,y in enumerate(obs[i][1])for x in [obs[i][0]]])
# Test whether 62's earlier pale tile line is a nosing or upper landing seam on train only.
rows=[]
for mode in [0,1]:
 base=obs[62]
 if mode:obs[62]=(base[0],[258.25]+base[1])
 p=least_squares(lambda p:residual(p,[60,61,62,63]),[.0,-2.95,.32,.175,ang0],bounds=([-2.,-3.4,.18,.09,ang0-.10],[2.,-2.45,.60,.25,ang0+.10]),loss='soft_l1',f_scale=1.0).x
 train=residual(p,[60,61,62,63]);hold=residual(p,[64]);print('mode',mode,p,'train',np.median(abs(train)),np.round(train,2),'hold',np.round(hold,2));rows.append([mode,p.copy(),float(np.median(abs(train))),float(np.median(abs(hold)))])
 obs[62]=base
mode,p,err,hold=min(rows,key=lambda v:v[2]);print('selected',mode,p,err,hold)
if mode:obs[62]=(obs[62][0],[258.25]+obs[62][1])
loo=[]
for i in [60,61,62,63]:
 q=least_squares(lambda p:residual(p,[j for j in [60,61,62,63]if j!=i]),p,bounds=([-2.,-3.4,.18,.09,ang0-.10],[2.,-2.45,.60,.25,ang0+.10]),loss='soft_l1',f_scale=1.0).x;e=residual(q,[i]);loo.append({'i':i,'medianPx':float(np.median(abs(e))),'maxPx':float(np.max(abs(e))),'parameters':q.tolist()})
r={'parameters':p.tolist(),'mode62IncludesHigherRidge':bool(mode),'selectedTrainingIndices':[60,61,62,63],'trainMedianLineVerticalPx':err,'heldoutTrainingIndex64MedianVerticalPx':hold,'rows':{str(i):{'observed':obs[i][1],'predicted':[float(predict(i,p,k,obs[i][0]))for k in range(len(obs[i][1]))]}for i in obs},'leaveOneViewOut':loo,'limits':'Ridge line positions from image intensity profiles, uniform upper flight model. Longitudinal axis allowed ±0.1rad around previous guard direction. Source64 excluded from fit, not whole photo reserve. Steps 0..10 visible in training62, lower landing/remaining stairs which are behind guard are not fitted. Infinite tread lines do not establish exact clear width or endpoints.'}
(O/'stair-ridge-fit-private.json').write_text(json.dumps(r,indent=2))
