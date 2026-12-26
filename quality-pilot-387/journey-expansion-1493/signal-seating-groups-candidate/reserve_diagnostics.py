import crop_context as cc
import json,numpy as np
O=cc.O;B=json.load(open(O/'bench-grade-fits-public.json'));TAR=json.load(open(O/'bench-targets-private.json'));poses=json.load(open(cc.P/'camera-registration-1505/journey-registered-poses-1505-private.json'))
# Manual actual visible top endpoints, reserve source image only. People or railing mask omitted. 
# EF free elevation is not selected; benchmark measures constrained physical candidate as-is.
obs={'BC':{'87':{'1':[461,335],'2':[642,359]},'92':{'2':[603,359]}},'CD':{'87':{'1':[472,341],'2':[637,358]}},'DE':{'92':{'1':[484,318],'2':[617,358]}},'EF':{'92':{'1':[488,326],'0':[592,356],'2':[642,349]},'97':{'1':[500,313],'0':[523,355],'2':[589,350]}}}
cc.F=1400;out={}
for k,rows in obs.items():
 rr={}
 for i,oo in rows.items():
  p=poses[int(i)];assert p['role']=='appearance-reserve';c=np.array(p['candidateCameraLocalM']);tar=np.array(TAR[k]['target']);q=np.array(B[k]['cornerXYZ'])
  rr[i]={j:float(np.linalg.norm(cc.project(c,q[int(j)],tar)-xy))for j,xy in oo.items()}
 allr=[x for row in rr.values()for x in row.values()]
 out[k]={'independentReservePhotos':sorted(rr),'visibleCornerCount':len(allr),'medianAbsolutePx':float(np.median(allr)),'individualErrorsPx':rr}
 print(k,out[k])
out['limits']='Manual coarse (~2–6px annotation uncertainty at 1400 focal-length perspective) visible endpoint comparison; independent whole-photo raw calibrated poses, not fitted to reserve. Some photos fully occluded; no inference behind people or sign/rail. Raw pose and local selected-grade mismatch included. Not an appearance-render test.'
(O/'bench-whole-reserve-validation-public.json').write_text(json.dumps(out,indent=2));(O/'bench-whole-reserve-observations-private.json').write_text(json.dumps(obs,indent=2))
