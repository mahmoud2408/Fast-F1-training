import pandas as pd,numpy as np
from pathlib import Path
import ast
M=ast.literal_eval(next(n.value for n in ast.parse(Path('model_comparison/external_session.py').read_text()).body if isinstance(n,ast.Assign) and n.targets[0].id=='MODELS'))
names=['Monza 22','Monza 24','Monza 25','Spain 22','France 22','Britain 22']
dirs=[Path('runs')/x for x in ['monza-2024-speeds','monza-2025-evaluation','spain-2022-evaluation','france-2022-evaluation','britain-2022-summary']]
base=Path('results/model_comparison')
D=[pd.read_csv(base/'aligned_predictions.csv').rename(columns={v:k for k,v in M.items()})]
H=[pd.read_csv(base/'seq2seq_by_horizon.csv')]
S=[[7.9115987,8.7933178]]
for d in dirs:
 if not d.exists():continue
 a=pd.read_csv(d/('speeds_by_time.csv.gz' if 'britain' in d.name else 'speeds_by_time.csv')).rename(columns={('seq2seq_h01' if k=='seq2seq' else k.replace('-','_'))+'_kmh':k for k in M}).dropna(subset=list(M))
 assert not a.duplicated(['LapNumber','Time_s']).any()
 D.append(a)
 m=pd.read_csv(d/'metrics.csv')
 H.append(m[m.ModelID=='seq2seq'])
 S.append([m[m.ModelID==k].MAE_kmh.iloc[0] for k in ['spatial-cnn-bilstm','mean-profile']])
E=[a[list(M)].sub(a.ObservedSpeed_kmh,axis=0) for a in D]
A=pd.DataFrame([e.abs().mean() for e in E]).T
R=pd.DataFrame([(e**2).mean()**.5 for e in E]).T
if __name__=='__main__':
 print(A.round(4));print(R.min(),R.idxmin());print(S)
 for a,e,h in zip(D,E,H):
  print(len(a),a.LapNumber.nunique(),e.abs().groupby(a.LapNumber).mean().idxmin(axis=1).value_counts().to_dict(),h.MAE_kmh.values[-2:],a.LapNumber.iloc[0])
 print(pd.read_csv('results/variability_analysis/per_lap_variability_metrics.csv').MeanSpeed.describe())
 for d in Path('data').glob('*2022'):
  b=pd.read_csv(d/'arima/reference_driver_all_laps_telemetry.csv');l=pd.read_csv(d/'laps_clean.csv');print(d,b.Driver.unique(),set(b.LapNumber)-set(l[l.Driver=='HAM'].LapNumber))

