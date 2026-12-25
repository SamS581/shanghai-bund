"""Mode-safe selection wrapper for 947's sparse whole-window fallback.
Invoke after 959 restore, 964 native Bank/Peace, and 947 window patch.
Requires actual non-night equivalence before promoting to final default."""
import bpy
prev=bpy.app.driver_namespace['apply_selected_923']
affected=[ma.node_tree.nodes.get('947 prior toggle') for ma in bpy.data.materials if ma.use_nodes and ma.node_tree.nodes.get('947 prior toggle')]
assert len(affected)==2
def apply_selected_986(mode):
 prev(mode)
 for n in affected:n.outputs[0].default_value=float(mode=='night')
bpy.app.driver_namespace['apply_selected_923']=apply_selected_986
print('986 selected generic night window mode-safe hook',len(affected),flush=True)
