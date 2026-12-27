"""Local source-photo registration for color transfer only. The selected
physical dusk geometry remains fixed; actual training source upper roof
anchors compensate residual crop/pose mismatch before mode radiance bake.
No whole-photo independent day/night references used."""
import json,numpy as np
from pathlib import Path
O=Path('quality-pilot-387/journey-expansion-1493/signal-east-multiview-1958');cams=json.load(open(O/'east-mode-corrected-cameras-private.json'));T=np.load(O/'east-shanghai-tower-refined-geometry-private.npz')['points'];S=np.load(O/'east-swfc-refined-geometry-private.npz')['points']
# Native actual roof marks in 7 source-training images; conservative lower
# visibility boundary prevents foreground skyline/trees entering tower skins.
# Tower roof uses topmost visible curved edge midpoint; WFC roof right/high edge.
marks={
'day-2-color':{'tower':[1767,274,720],'swfc':[1626,563,711]},
'commons165':{'tower':[3055,237,1050],'swfc':[2912,739,1020]},
'owner-night-00':{'tower':[903,452,585],'swfc':[846,522,545]},
'owner-night-02':{'tower':[774,527,665],'swfc':[712,614,638]},
'owner-night-04':{'tower':[977,449,600],'swfc':[906,542,560]},
'owner-night-05':{'tower':[1010,386,575],'swfc':[919,498,532]},
'owner-night-06':{'tower':[1063,400,615],'swfc':[978,526,548]}}
out={};rep=[]
for name,mark in marks.items():
 q=cams[name];A=np.array(q['frameMap']);C=np.array(q['originMap']);K=np.array(q['K']);out[name]={}
 for label,P in [('tower',T[-1,:-1]),('swfc',S[S[:,1]>491.99])]:
  co=(P-C)@A.T;uv=co[:,:2]/co[:,2,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
  y=uv[:,1].min();sel=uv[:,1]<y+max(.8,K[1,1]/1500)
  strongest=np.array([np.median(uv[sel,0]),y]);target=np.array(mark[label][:2],float);shift=target-strongest
  # Retain exact selected mesh. This is photo texture lookup registration,
  # not a change to source camera, scene, or reserve camera pose.
  out[name][label]={'shiftPixels':shift.tolist(),'actualRoofMark':target.tolist(),'predictedRoof':strongest.tolist(),'maximumSourceY':mark[label][2]}
  rep.append({'source':name,'landmark':label,'nativePhotoRegistrationShift':shift.tolist(),'maximumSourceYPx':mark[label][2]})
(O/'east-two-tower-mode-local-texture-registration-private.json').write_text(json.dumps(out,indent=2));(O/'east-two-tower-mode-local-texture-registration-public.json').write_text(json.dumps({'limits':'Manual actual training-photo roof anchors align color lookups with the fixed physical dusk mesh. This is localized appearance registration, not refined camera geometry, and not independent validation. Lower occlusion bounds conservatively annotated from actual source.','rows':rep},indent=2));print(rep)
