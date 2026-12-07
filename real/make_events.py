"""US-101 (NGSIM) real-data 'speed adjustment' table: for each vehicle-frame with a leader in the same lane,
dv = v_leader - v_ego (m/s; negative = closing), dvn = ego speed change over the next 2 s (m/s)."""
import pandas as pd, numpy as np, sys
FT = 0.3048; cols = "Vehicle_ID Frame_ID Total_Frames Global_Time Local_X Local_Y Global_X Global_Y v_Length v_Width v_Class v_Vel v_Acc Lane_ID Preceeding Following Space_Hdwy Time_Hdwy".split()
out = []
for k, f in enumerate(['trajectories-0750am-0805am', 'trajectories-0805am-0820am', 'trajectories-0820am-0835am']):
    d = pd.read_csv(f'/home/claude/us101_raw/traj/{f}.txt', sep=r'\s+', header=None, names=cols, usecols=['Vehicle_ID', 'Frame_ID', 'v_Vel', 'Lane_ID', 'Preceeding', 'Space_Hdwy', 'v_Class'])
    d['v'] = d.v_Vel*FT; d = d[d.Lane_ID.between(1, 5)].copy()
    v = d.set_index(['Vehicle_ID', 'Frame_ID']).v
    lead = d.merge(d[['Vehicle_ID', 'Frame_ID', 'v']].rename(columns={'Vehicle_ID': 'Preceeding', 'v': 'vl'}), on=['Preceeding', 'Frame_ID'], how='inner')
    fut = d[['Vehicle_ID', 'Frame_ID', 'v', 'Lane_ID']].copy(); fut['Frame_ID'] -= 20; fut = fut.rename(columns={'v': 'vf', 'Lane_ID': 'lf'})
    e = lead.merge(fut, on=['Vehicle_ID', 'Frame_ID'], how='inner'); e = e[(e.lf == e.Lane_ID) & (e.Preceeding > 0) & (e.Space_Hdwy > 0)]
    e['dv'] = e.vl-e.v; e['dvn'] = e.vf-e.v; e['veh'] = e.Vehicle_ID+k*100000; e['period'] = k
    out.append(e[['veh', 'period', 'Frame_ID', 'v', 'dv', 'dvn', 'Space_Hdwy']].iloc[::5])      # every 0.5 s
E = pd.concat(out); E.to_csv('real/us101_events.csv', index=False)
print(E.shape, E.veh.nunique()); print(E[['v', 'dv', 'dvn', 'Space_Hdwy']].describe().round(2).T[['mean', 'std', 'min', '50%', 'max']])
print('share |speed change over 2 s| >= 2 m/s:', (E.dvn.abs() >= 2).mean().round(3), ' braking<=-2:', (E.dvn <= -2).mean().round(3), ' accel>=2:', (E.dvn >= 2).mean().round(3))
bins = np.arange(-8, 8.1, 1.0); E['b'] = pd.cut(E.dv, bins); g = E.groupby('b', observed=True).apply(lambda x: pd.Series(dict(n=len(x), strong=(x.dvn.abs() >= 2).mean(), brake=(x.dvn <= -2).mean(), acc=(x.dvn >= 2).mean())))
print(g.round(3).to_string())
