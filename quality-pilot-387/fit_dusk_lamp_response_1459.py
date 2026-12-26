"""Fit bounded effective scene lamp intensity by actual isolated linear
render response and source-only shared illumination coefficient. 8x
actual EXR validates additive prediction; radial interval withheld from
fit. Approximate effective virtual scene lighting, not measured watts."""
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR']='1'
import cv2,json,numpy as np
from pathlib import Path
from scipy.optimize import minimize_scalar
p=Path('quality-pilot-387/route-native-joints-1399/dusk-material-light-fit-1440');d=p/'response-1459';D=json.load(open(d/'scene-response-1459-public.json'));W=json.load(open(p/'relative-lamp-weights-1440-private.json'));k=float(next(q for q in W['models']if q['directionalFraction']==0 and not q['individualLampWeights'])['relativeWeights'][0]);S=json.load(open(p/'radial-source-1463/radial-source-1463-public.json'));directFit=S['roleStats']['fit']['0'];directReserve=S['roleStats']['reserve']['0'];assert directFit['cameraGroups']>=20 and directReserve['cameraGroups']>=10 and directReserve['fractionNearBrighter']>.75;nearFarFit=float(directFit['medianNearFarContrastLogLuma']);nearFarReserve=float(directReserve['medianNearFarContrastLogLuma']);rows=[]
for q in D['rows']:
 z=q['stationM'];s=d/('station-'+str(int(z)));A=[]
 for i in (0,1,8):
  a=cv2.imread(str(s/f'power-{i}.exr'),cv2.IMREAD_UNCHANGED);assert a is not None and a.shape[2]>=3;a=a[...,:3][...,::-1];assert np.isfinite(a).all();A.append(a@np.asarray([.2126,.7152,.0722],'f4'))
 ambient,base,high=A;response=base-ambient;y,x=np.mgrid[:ambient.shape[0],:ambient.shape[1]];X=(x+.5-ambient.shape[1]/2)*q['orthoWidthM']/ambient.shape[1];Y=(y+.5-ambient.shape[0]/2)*q['orthoWidthM']/ambient.shape[1];rad=np.hypot(X,Y);roi=(rad>2)&(rad<7.6)&(X<-.5)
 # Reduce sampling noise in physically meaningful radial annuli.
 band=np.arange(2.0,7.6,.35);values=[]
 for a in band:
  m=roi&(rad>=a)&(rad<a+.35)
  if m.sum()<100:continue
  rr=float(np.median(rad[m]));values.append([rr,*[float(np.median(v[m]))for v in A],int(m.sum())])
 v=np.array(values);r=v[:,0];A0,A1,A8=v[:,1:4].T;delta=np.maximum(A1-A0,1e-6);pred8=A0+8*delta;additivity=float(abs(pred8-A8).sum()/max(abs(A8-A0).sum(),1e-7));height=q['lampHeightRelativeGroundM'];dist=np.hypot(height,r);kernel=height/(dist*(dist**2+.05));target=k*kernel;target-=np.median(target);fit=(r<4.10)|(r>5.10);reserve=~fit
 def centered(a):
  l=np.log(np.maximum(a,1e-7));return l-np.median(l)
 def pred(scale):return centered(A0+scale*delta)
 def err(scale,mask):return float(np.mean(abs(pred(scale)[mask]-target[mask])))
 def contrast(scale):
  a=pred(scale);return float(np.median(a[(r>=2)&(r<=4)])-np.median(a[(r>=6)&(r<=7.6)]))
 # Direct source cross-check is the TRUSTED light-stone class only;
 # dark stripe observations have materially stronger/confounded contrast.
 # Isolated far interval stops at 7.6 rather than 9 m source, approximate.
 optimum=float(minimize_scalar(lambda x:err(x,fit)+.4*abs(contrast(x)-nearFarFit),bounds=(.25,32.),method='bounded').x);e0=err(1.,reserve);e1=err(optimum,reserve);d0=abs(contrast(1.)-nearFarReserve);d1=abs(contrast(optimum)-nearFarReserve);qual=bool(additivity<.25 and e1<e0*.80 and d1<d0*.85 and optimum<31.5 and optimum>.5)
 rows.append({'stationM':z,'sharedSourceFitCoefficient':k,'radialMetricBins':len(r),'additive8XValidationNormalizedError':additivity,'fittedEffectiveEnergyMultiplier':optimum,'reservedRadialBinCount':int(reserve.sum()),'reservedLogProfileBaselineError':e0,'reservedLogProfileCandidateError':e1,'reservedRadialReductionPct':100*(1-e1/max(e0,1e-9)),'directLightSourceFitNearFarLogContrast':nearFarFit,'directLightSourceGeometryReserveNearFarLogContrast':nearFarReserve,'actualPriorNearFarLogContrast':contrast(1.),'actualCandidateNearFarLogContrast':contrast(optimum),'directReserveContrastReductionPct':100*(1-d1/max(d0,1e-9)),'qualified':qual,'effectiveProfileSamples':v.tolist()})
qualified=[q['fittedEffectiveEnergyMultiplier']for q in rows if q['qualified']];rep={'stations':rows,'qualifiedStationCount':len(qualified),'candidateGlobalEffectiveMultiplier':float(np.median(qualified))if len(qualified)==3 else None,'qualifiedPhysicalResponseCandidate':bool(len(qualified)==3 and max(qualified)/min(qualified)<2.5),'limits':'Actual isolated linear radiance with same configured dusk world and physical representative point lights. Shared source relative log irradiation coefficient, approximate target. Independent radial interval, direct same-material light stone source-camera reserve contrast and actual 8x additivity check. Source far bin to 9m versus isolated 7.6m, approximate; not real watts, surrounding occlusion, or source appearance render. Full-route independent test required.'};(d/'lamp-response-1459-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
