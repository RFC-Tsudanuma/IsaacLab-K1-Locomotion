import ast, math, torch, types
import os; SRC=os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../source/isaaclab_k1_locomotion/isaaclab_k1_locomotion/tasks/manager_based/dribble_target/mdp/commands.py")
tree=ast.parse(open(SRC).read())
want={"planner_legs","truncate_legs","vertex_indices_mask","densify_polyline","limit_accel_torch","path_speed_profile","path_length"}
g={"torch":torch,"math":math}
for nd in tree.body:
    if isinstance(nd,ast.FunctionDef) and nd.name in want: exec(compile(ast.Module([nd],[]),"x","exec"),g)
    if isinstance(nd,ast.ClassDef) and nd.name=="WaypointPose2dCommand":
        meths={f.name:f for f in nd.body if isinstance(f,ast.FunctionDef)}
ns={}; exec(compile(ast.Module([meths["_replan_from_ball"],meths["_planner_paths"]],[]),"m","exec"),{**g,**{k:g[k] for k in want}},ns)
torch.manual_seed(0); sp=0.1; m=640
SPD={"v_max":0.8,"a_lat_max":0.25,"a_acc":0.4,"a_dec":0.5,"lookahead_m":1.0}
# 1) planner legs
L=planner_legs=g["planner_legs"](1000,"cpu",24,(2.0,6.0),0.8,(1/3,1/3,1/3),90.0)
pts,cnt=g["truncate_legs"](L,torch.full((1000,),20.0))
ln=g["path_length"](pts,cnt); print("len target 20 -> min/med/max",ln.min().item(),ln.median().item(),ln.max().item(), "legs",(cnt//3).float().mean().item())
dense,n=g["densify_polyline"](torch.cat([torch.zeros_like(pts[:,:1]),pts],1),cnt+1,sp,m)
v,t=g["path_speed_profile"](dense,n,sp,SPD); print("time med",t.median().item(),"v min interior med", v[:, 1:50].min(1).values.median().item())
vm=g["vertex_indices_mask"](pts,cnt,sp,m); print("vertices per path",vm.sum(1).float().mean().item(), "end marked", bool(vm[torch.arange(1000),n-1].all()))
# corner speed for 90deg polyline
pp=torch.tensor([[[3.0,0.0],[3.0,3.0]]]); d2,n2=g["densify_polyline"](torch.cat([torch.zeros(1,1,2),pp],1),torch.tensor([3]),sp,m)
v2,_=g["path_speed_profile"](d2,n2,sp,SPD); print("90deg corner v",round(v2[0,30].item(),3), "min", round(v2[0,5:55].min().item(),3))
# v_start
v3,_=g["path_speed_profile"](d2,n2,sp,SPD,v_start=torch.tensor([0.6])); print("v_start .6 -> v0",round(v3[0,0].item(),3),"v1",round(v3[0,1].item(),3), "no vstart v0", v2[0,0].item())
# 2) planner paths time matching
class D: pass
o=D(); o.cfg=types.SimpleNamespace(dense_max_points=m,dense_spacing=sp,planner_max_legs=24,planner_leg_length=(2.0,6.0),planner_obstacle_radius=0.8,planner_vertex_probs=(1/3,)*3,planner_junction_turn_deg=90.0)
o.device="cpu"; o.speed_params=SPD
k=200; arc=torch.cumsum(torch.full((k,m),sp),1)-sp; T=torch.empty(k).uniform_(30,60); Lp=T*0.75
cntp=(Lp/sp).long()+1; xs=torch.minimum(arc,Lp[:,None]); picked={"points":torch.stack([xs,torch.zeros_like(xs)],2),"speeds":torch.zeros(k,m),"hold_s":torch.zeros(k,m),"count":cntp,"time_s":T.clone()}
pl=torch.rand(k)<0.5
ns["_planner_paths"](o,picked,pl)
print("planner time vs target (ratio med/min/max)",(picked["time_s"][pl]/T[pl]).median().item(),(picked["time_s"][pl]/T[pl]).min().item(),(picked["time_s"][pl]/T[pl]).max().item(), "count max",picked["count"].max().item())
# 3) replan
o.cfg=types.SimpleNamespace(**vars(o.cfg),replan_curve_anchor_m=1.0,speed_stages=None)
n_e=2; P=torch.zeros(n_e,m,2); s=torch.arange(m)*sp; P[:,:,0]=s.clamp(max=10.0); o.path_w=P.clone(); o.path_n=torch.tensor([101,101]); o.progress=torch.tensor([30,30])
o.path_v=torch.full((n_e,m),0.8); o.path_hold=torch.zeros(n_e,m); o.vertex_mask=torch.zeros(n_e,m,dtype=torch.bool); o.vertex_mask[:,100]=True; o.vertex_mask[0,50]=True
o.env_planner=torch.tensor([True,False]); o.v_ref=torch.tensor([0.5,0.5]); o.path_dist=torch.zeros(2); o.stop_idx=torch.full((2,),m); o.stop_timer=torch.zeros(2)
o.replan_timer=torch.zeros(2); o.replan_count=torch.zeros(2); o.replanned=torch.zeros(2,dtype=torch.bool); o.last_replan_step=torch.zeros(2,dtype=torch.long)
o._env=types.SimpleNamespace(common_step_counter=7); ball=torch.tensor([[3.0,0.3],[3.0,0.3]]); o._tracked_xy=lambda: ball
ns["_replan_from_ball"](o,torch.tensor([0,1]))
for e in range(2):
    nn=int(o.path_n[e]); print("env",e,"planner" if e==0 else "curve","new_n",nn,"start",o.path_w[e,0].tolist(),"pt@leg end",o.path_w[e,4].tolist(),o.path_w[e,5].tolist(),"end",o.path_w[e,nn-1].tolist(),"pad",o.path_w[e,nn+3].tolist(),"vertices",torch.nonzero(o.vertex_mask[e]).flatten().tolist(),"v0..3",[round(x,3) for x in o.path_v[e,:4].tolist()])
print("count",o.replan_count.tolist(),o.replanned.tolist(),o.progress.tolist())
