import sys,pickle,numpy as np
sys.path.insert(0,'src'); sys.path.insert(0,'scripts')
import run_cases as rc
from tetherscale import TetherSystem, simulate, straight_state
jobs,_=rc.build_jobs()
name,tet,env,ic,no,rt=[j for j in jobs if j[0]=='D_saddle_w0.5_pf0'][0]
s=TetherSystem(tet,env); y0=straight_state(s,**dict(ic))
r=simulate(s,y0,n_orbits=0.4,n_out=161,rtol=rt)
P=r.positions() if hasattr(r,'positions') else None
Q=r.nd_positions()   # dimensionless (x/L)
out={'Q0':Q[0],'Q133':Q[133],'tau133':r.tau[133]}
pickle.dump(out,open('results/fig1_nodes.pkl','wb'))
print(Q[0][[0,-1]], Q[133][[0,-1]], r.tau[133])
