"""Mode-safe paving selection wrapper. Invoke after 969 physical gating.
Use the actual-tested day and dusk variants; restore original photographic
blend for the night mode until independent night test."""
import bpy
prev=bpy.app.driver_namespace['apply_selected_923'];nodes=[]
for ma in bpy.data.materials:
 if not ma.use_nodes or not ma.name.startswith('physically tiled paving tile-'):continue
 n=ma.node_tree.nodes;l=ma.node_tree.links
 for k in ['Mix (Legacy).002','Mix (Legacy).003']:
  m=n.get(k)
  if m is None or not m.inputs[0].is_linked:continue
  q=m.inputs[0].links[0].from_node
  if q.type!='MATH' or q.operation!='MULTIPLY' or not q.name.startswith('969 ') or not q.inputs[1].is_linked:continue
  gate=q.inputs[1].links[0].from_socket;t=n.new('ShaderNodeValue');t.name='989 enable tested diffuse gate'
  def math(op,x,y):
   v=n.new('ShaderNodeMath');v.operation=op
   for j,a in enumerate([x,y]):
    if isinstance(a,(float,int)):v.inputs[j].default_value=float(a)
    else:l.new(a,v.inputs[j])
   return v.outputs[0]
  val=math('ADD',1.,math('MULTIPLY',t.outputs[0],math('SUBTRACT',gate,1.)))
  l.new(val,q.inputs[1]);nodes.append(t)
assert len(nodes)==19,len(nodes)
def mode989(mode):
 prev(mode)
 for t in nodes:t.outputs[0].default_value=float(mode in ('day','dusk'))
bpy.app.driver_namespace['apply_selected_923']=mode989
print('989 mode-safe paving gates',len(nodes),flush=True)
