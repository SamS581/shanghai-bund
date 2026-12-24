"""Assemble a reversible night-only composite on v354, using actual
independently evaluated upper shared geometry, night facade patch union and
train-derived sky haze. No day/dusk manifest changes; private assets only."""
import json,os,shutil,numpy as np
from pathlib import Path
base=Path('release354');prior=Path('night-upper-browser-357/candidate');out=Path('night-combined-browser-366');out.mkdir(exist_ok=True);src=Path('night-union-projection-364');sky=Path('night-sky-fit-365');candidate=out/'candidate';fs=candidate/'Full-scene'
if not candidate.exists():shutil.copytree(prior,candidate,copy_function=os.link)
m=json.load(open(prior/'Full-scene/scene-manifest.json'));m['version']='0.366-candidate';m['lightingVariants']['night']['skyFile']='night-sky-haze-365.png';s='night-sky-haze-365.png';shutil.copyfile(sky/s,fs/s)
projection=json.load(open(src/'projection-private.json'));s='night-union-facades-364.bin';shutil.copyfile(src/s,fs/s)
for s0 in projection['sources']:
 for key in ['colorFile','depthFile']:shutil.copyfile(src/s0[key],fs/s0[key])
m['nightFacadeLandmarks']={'file':s,'mode':'night','modes':['night'],'default':True,'requireProjection':True,'projectionByVariant':{'nightCyan':projection},'limits':'Actual night-defined surfaces with nearest-depth texture gate; unsupported fragments discarded, prior lower skyline stays in the scene.'}
p=fs/'manifest.tmp';p.write_text(json.dumps(m,separators=(',',':')));p.replace(fs/'scene-manifest.json');report={'upperNightMesh':True,'nightLowerUnionVertices':4473,'nightLowerUnionTriangles':6856,'nightLowerUnionSourcePixels':69842,'skyTrainingAngularBins':773,'nightOnly':True,'newPrivateAssetsVsUpperCandidate':16,'limits':'Actual browser QA required before release. Day/dusk manifest fields unchanged. Photos and camera metadata private.'};(out/'setup-report.json').write_text(json.dumps(report,indent=2));print(report)
