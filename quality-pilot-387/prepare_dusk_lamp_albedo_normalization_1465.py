"""Conditional physical material brightness normalization after a validated
isolated lamp response. Same source-derived 1437 chroma and geometry;
scale light/dark base color to compensate median modeled irradiance
increase across the actual isolated ground radial sample bins. Do not
fit whole-photo source reserves. Actual combined test required.
"""
import json,numpy as np
from pathlib import Path
p=Path('quality-pilot-387/route-native-joints-1399');d=p/'dusk-material-light-fit-1440/response-1459';D=json.load(open(d/'lamp-response-1459-public.json'));assert D['qualifiedPhysicalResponseCandidate'];S=float(D['candidateGlobalEffectiveMultiplier']);G={q['tile']:q for q in json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']['tiles']};Q=json.load(open(p/'dusk-swatch-1436/candidate-dusk-palette-1436-public.json'));stations=[]
for a in D['stations']:
 v=np.asarray(a['effectiveProfileSamples']);R=v[:,0];ambient=v[:,1];base=v[:,2];delta=np.maximum(base-ambient,0);ratio=(ambient+S*delta)/np.maximum(base,1e-5);m=(R>=2.5)&(R<=7.5);gain=float(np.clip(1/np.median(ratio[m]),.72,1.12));stations.append({'stationM':a['stationM'],'modeledMedianIrradianceRatio':float(np.median(ratio[m])),'candidateDiffuseGain':gain})
rows=[]
for q in Q['tiles']:
 z=float(np.mean(G[q['tile']]['boundsXZ'][1::2]));s=float(np.interp(z,[a['stationM']for a in stations],[a['candidateDiffuseGain']for a in stations]));rows.append({'tile':q['tile'],'diffuseGain':s,'lightLinearColor':(np.asarray(q['light']['candidateLinearAlbedo'])*s).tolist(),'darkLinearColor':(np.asarray(q['dark']['candidateLinearAlbedo'])*s).tolist()})
rep={'effectiveMultiplier':S,'stations':stations,'tiles':rows,'limits':'Candidate bounded relative diffuse normalization using isolated physical irradiance response only, not fitted heldout photos or true material reflectance. Dusk-specific; actual combined lighting and material evaluation required.'};(d/'normalization-1465-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
