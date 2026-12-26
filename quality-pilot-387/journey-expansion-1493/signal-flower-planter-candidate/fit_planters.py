from initial_fit import fit
from crop_context import *
target=[176.,-5.1,518.2];focal=1100
# Top white body corner at free (right) end, visible two face junction and red mound apex/center. 
tracks={
'end_outer_top_corner':{58:[647,351],59:[626,351],60:[617,346],61:[610,349],62:[599,348],63:[587,349],64:[563,348]},
'end_near_top_corner':{58:[615,349],59:[597,348],60:[589,347],61:[578,348],62:[566,349],63:[557,349],64:[531,348]},
'end_outer_base_corner':{58:[637,373],59:[622,372],60:[616,368],61:[607,368],63:[585,371],64:[561,369]},
'end_flower_center':{58:[622,333],59:[604,337],60:[594,330],61:[585,332],62:[575,337],63:[565,338],64:[541,338]},
'module1_flower_center':{58:[585,318],59:[568,326],60:[553,324],61:[548,326],62:[536,330],63:[526,335],64:[506,338]},
'module2_flower_center':{58:[552,307],59:[531,318],60:[514,315],61:[509,319],62:[496,326],63:[486,330],64:[468,332]},
'module3_flower_center':{58:[519,295],59:[493,309],60:[476,308],61:[469,312],62:[455,321],63:[446,327],64:[428,328]},
'module4_flower_center':{58:[487,282],59:[455,299],60:[439,302],61:[428,307],62:[414,317],63:[406,325],64:[388,326]},
}
rows={}
for k,d in tracks.items():
 p,e=fit(d,target,focal);loo={i:float(np.linalg.norm(fit({j:xy for j,xy in d.items()if j!=i},target,focal)[0]-p))for i in d}
 rows[k]={'xyz':p.tolist(),'errorsPx':e,'medianPx':float(np.median(list(e.values()))),'leaveOneOutPositionShiftM':loo}
 print(k,p,np.round(list(e.values()),1))
(O/'planter-tracks-private.json').write_text(json.dumps({'tracks':tracks,'fits':rows},indent=2))
