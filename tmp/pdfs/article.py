from study import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
from reportlab.lib.colors import HexColor
from pathlib import Path
for k,f in zip('rbst',['calibri','calibrib','georgia','georgiab']):fm.registerFont(TTFont(k,'C:/Windows/Fonts/'+f+'.ttf'))
pdf='output/pdf/F1_speed_forecasting_study.pdf'
c=Canvas(pdf,pagesize=(595,842))
c.setTitle('Forecasting Formula 1 speed across seasons and circuits')
ink='#142F43'; teal='#007668'; red='#BE4A2C'; gray='#496273'; pale='#E7F4F0';light='#F1F5F7';blue='#3063A0'; white='#FFFFFF'
def txt(x,y,v,z=11,f='r',col=ink,align='left'):
 c.setFillColor(HexColor(col));c.setFont(f,z)
 getattr(c,{'left':'drawString','right':'drawRightString','center':'drawCentredString'}[align])(x,842-y,str(v))
def box(x,y,w,h,col):
 c.setFillColor(HexColor(col));c.rect(x,842-y-h,w,h,fill=1,stroke=0)
def line(x,y,u,v,col=gray,w=.6):
 c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,842-y,u,842-v)
def para(y,v,z=11.6,w=503,x=46,f='r',col=ink,step=15.3):
 for l in simpleSplit(v,f,z,w):txt(x,y,l,z,f,col);y+=step
 return y
def cap(y,v):return para(y,v,10.4,col=gray,step=13)
def head(i,section,title):
 if i>1:c.showPage()
 txt(46,34,'MOTORSPORT   /   FORECASTING STUDY',9,'b',teal);txt(549,34,section.upper(),9,'b',gray,'right');line(46,45,549,45)
 line(46,795,549,795);txt(46,813,'FORMULA 1 TELEMETRY     /     INTERIM RESEARCH REPORT                                     30 DEC 2026',8.5,'b',gray);txt(549,813,'%02d   /   08'%i,9,'b',ink,'right')
 if title:txt(46,85,title,22,'t')
def sub(y,v):txt(46,y,v,14,'t',teal)
def table(y,heads,rows,widths,h=22,z=10.6,bests=None):
 for i,row in enumerate([heads]+rows):
  x=46;box(x,y,503,h,ink if not i else light if i%2 else white)
  for j,(v,w) in enumerate(zip(row,widths)):
   best=i and bests and (i-1,j) in bests
   if best:box(x,y,w,h,pale)
   assert fm.stringWidth(str(v),'b',z)<w-5,(v,w)
   txt(x+6 if not j else x+w-6,y+h*.68,v,z,'b' if not i or best or j==0 else 'r',white if not i else teal if best else ink,'left' if not j else 'right');x+=w
  y+=h
 line(46,y,549,y);return y
def flow(y,items):
 w=(503-18*(len(items)-1))/len(items)
 for i,(a,b) in enumerate(items):
  x=46+i*(w+18);box(x,y,w,53,pale if i%2 else light)
  txt(x+w/2,y+21,a,11.3,'b',teal,'center');txt(x+w/2,y+37,b,9.7,'r',ink,'center')
  if i:
   line(x-16,y+26,x-3,y+26);line(x-8,y+22,x-3,y+26);line(x-8,y+30,x-3,y+26)
def chart(y,h,series,ticks,limit,labels,unit):
 x=79;w=460
 txt(46,y-17,unit,9.4,'b',gray)
 for i,(v,col) in enumerate(series):
  a=540-sum(fm.stringWidth(s,'b',10)+26 for s in labels[i:]);line(a,y-20,a+11,y-20,col,2);txt(a+15,y-17,labels[i],10,'b',col)
 for t in ticks:
  b=y+h*(1-t/limit);line(x,b,x+w,b,'#CBD9DE');txt(x-7,b+3,str(t),9,'r',gray,'right')
 for v,col in series:
  pts=list(v);p=c.beginPath()
  for j,u in enumerate(pts):
   a=x+w*j/(len(pts)-1);b=842-y-h*(1-u/limit)
   (p.lineTo if j else p.moveTo)(a,b)
  c.setStrokeColor(HexColor(col));c.setLineWidth(1.6);c.drawPath(p)
def ticks(y,values):
 for i,v in enumerate(values):txt(79+460*i/(len(values)-1),y,v,9.4,'r',gray,'center')
assert len(D)==6
head(1,'Abstract & principal findings','')
txt(46,92,'Forecasting Formula 1 speed',29,'t')
txt(46,130,'across seasons and circuits',29,'t')
txt(46,163,'From ARIMA to recurrent neural networks on Lewis Hamilton’s telemetry',14,'r',teal)
sub(207,'Abstract')
para(232,'Can a model trained on one driver at one circuit anticipate speed on another circuit? We first compared a standard long short-term memory network (LSTM) with ARIMA at Monza. We then varied memory, depth and input processing, trained networks to correct statistical forecasts and averaged two complementary predictions. We evaluated 17 temporal methods on identical targets within each race and assessed two full-lap profiles separately.')
para(325,'For a forecast 0.1 seconds ahead, the lowest mean absolute error (MAE) was 0.482 km/h on the 2022 Monza test laps. With the models held fixed, the best results were 0.435 km/h in 2024 and 0.465 km/h in 2025 at Monza. The ranking changed away from Monza. ARIMA led in Spain and France. ARIMAX narrowly led in Britain. Even away from Monza, the standard LSTM reduced error by more than 60% relative to repeating the last speed.')
sub(438,'One driver, six evaluation sets')
for i,name in enumerate(names):
 y=468+i*31;k=A[i].idxmin();txt(46,y,name,11,'b');box(122,y-10,230,10,light);box(122,y-10,A[i].min()*290,10,teal if i<3 else blue);txt(361,y,'%.3f'%A[i].min(),11,'b');txt(406,y,M[k].split(' (')[0],10.7)
cap(662,'Figure 1. Lowest matched MAE in km/h for each race, measured from zero. Green marks Monza and blue marks other tracks. Each bar selects the best method after scoring, so the series describes the observed leaders rather than the performance of one preselected system.')
para(728,'The strongest evidence for transfer concerns the next sample of a resampled speed trace. Forecasting a whole lap or a different driver remains a separate research question.',12.2,f='s',step=18)
head(2,'01   /   Data and methods','From race telemetry to a fair test')
para(115,'We began by examining speed along the circuit, corner difficulty and variation between laps. Across 42 retained Monza 2022 laps, mean lap speeds ranged from 231.5 to 244.9 km/h. This spread prompted us to ask how much the recent driving history adds to a fixed speed profile.')
flow(177,[('Race records','speed and controls'),('Lap filtering','one driver'),('10 Hz grid','within each lap'),('Next speed','100 ms ahead')])
cap(249,'Figure 2. Temporal preparation. Each window ends before the target sample. Offline interpolation can use measurements on both sides of a grid point, which makes the experiment easier than a live forecast from irregular sensor updates.')
sub(314,'A chronological split at Monza')
para(338,'The first 26 eligible laps trained the network, the next seven guided model selection and the last nine formed the test set. These were laps 39–46 and 52. We kept whole laps together, fitted scaling on training data and reused saved parameters for the external runs.')
table(397,['Evaluation set','Source','Laps','Common targets','Purpose'],[[names[i],('OpenF1' if i in (1,2) else 'FastF1'),a.LapNumber.nunique(),f'{len(a):,}',('Held-out laps' if i==0 else 'Later season' if i<3 else 'New circuit')] for i,a in enumerate(D)],[100,83,60,130,130],21)
cap(564,'Table 1. Hamilton was the reference driver throughout. Sample counts refer to the intersection of 17 forecasts at 0.1 s. The same 2024 session appears only once. Adjacent windows overlap.')
sub(616,'Why the data sources differ')
para(641,'FastF1 supplied the 2022 data [1]. We reduced the prepared 100 Hz grid to 10 Hz. When the 2024 timing feed was unavailable, we used OpenF1 [2] for the later Monza races, with sessions 9590 and 9912 resampled to 10 Hz. We excluded starts, pit transitions and long telemetry gaps, reserving laps 2 and 6 respectively for geometry.')
para(726,'At Silverstone, lap 33 had telemetry but no matching cleaned tyre record. We removed it from both input streams in a working copy before evaluation. No tyre value was invented.')
head(3,'02   /   Model development','What each experiment changed')
sub(124,'The first comparison')
para(149,'The original ARIMA experiments selected orders by Akaike information criterion [3]. Holding out a track section gave 0.558 km/h MAE for ARIMA(2,0,3). Holding out separate laps gave 0.527 for ARIMA(4,1,3). Those tests used different samples. For the neural comparison we therefore used the statistical forecasts from the hybrid pipeline on the same timestamps.')
flow(223,[('20 × 4 inputs','2 s of history'),('LSTM cell','gated memory'),('Linear output','speed correction'),('Add last speed','next prediction')])
cap(296,'Figure 3. The first LSTM [4] sees speed, throttle, brake and distance. Its forget gate retains selected memory, its input gate writes new information and its output gate exposes a state for prediction. A zero correction reproduces persistence.')
para(361,'The standard LSTM reduced matched MAE from 0.551 for ARIMA to 0.543 km/h at Monza. The gain was small enough to motivate a broader search. Adding a second recurrent layer brought MAE to 0.500. A bidirectional layer read the same past window in both directions and reached 0.520 without consulting the target.')
sub(448,'Alternative ways to use the same history')
para(473,'CNN-LSTM and CNN-BiLSTM first extract local patterns, such as a sudden throttle release. Attention learns which past states deserve more weight [5]. The encoder-decoder uses a compressed history to generate ten successive speeds [6]. Its first output can be scored alongside the one-step models, although its training objective covers all ten.')
para(550,'We also tested compact variants inspired by xLSTM [7]. The sLSTM uses scalar memory with exponential gating. The mLSTM writes associations into matrix memory. The combined xLSTM scored 0.508 km/h, ahead of either individual variant on the Monza test laps. These are project adaptations of ideas originally studied in language modelling.')
sub(637,'Combining statistical and learned forecasts')
para(662,'ARIMA uses the recent speed sequence. ARIMAX adds previous track difficulty, tyre age and a hard-tyre indicator. The hybrid networks learn a correction to a statistical forecast. Finally, we averaged ARIMA + Deep LSTM and standalone Deep LSTM with equal weights. This last step required no additional fitting.')
cap(750,'Development record. The original LSTM log covers 60 epochs. Validation RMSE fell from 1.404 km/h at epoch 1 to its lowest logged value of 0.882 at epoch 54.')
head(4,'03   /   Results','Which methods transferred best?')
para(116,'We calculated absolute speed error at each shared timestamp and averaged within each race. Each column compares the same targets across methods. Green cells mark the smallest unrounded MAE. M22, M24 and M25 denote Monza, all other races took place in 2022.')
keys=list(A[0].sort_values().index)
table(175,['Method','M22','M24','M25','Spain','France','Britain'],[[M[k].split(' (')[0]]+[f'{v:.3f}' for v in A.loc[k]] for k in keys],[155,55,55,55,57,62,64],21,10.6,{(keys.index(A[i].idxmin()),i+1) for i in range(6)})
cap(573,'Table 2. Matched MAE in km/h, ordered by Monza 2022. Seq2Seq contributes its first step. Persistence repeats the current speed. ARIMA and ARIMAX are the fixed baselines used by the hybrids. Rounding can obscure small differences.')
sub(636,'Why the ranking matters')
para(660,'At Monza in 2022, averaging reduced MAE by 11.2% relative to the original LSTM and by 77.1% relative to persistence. In 2024 the shallow ARIMA hybrid edged the deep hybrid by 0.0035 km/h. Such a narrow gap offers little evidence that one depth is generally superior.')
para(730,'The next season, ARIMA + Deep LSTM led on 13 of 17 laps. Its lead therefore extends beyond a few isolated timestamps, although every lap still comes from the same race.')
head(5,'04   /   Error analysis','Where a small average hides risk')
a=D[2].query('LapNumber==10').reset_index(drop=True)
k='arima-deep-lstm'
j=a.ObservedSpeed_kmh.diff().idxmin()
start=max(0,min(j-35,len(a)-81));a=a.iloc[start:start+81]
chart(144,125,[(a.ObservedSpeed_kmh,ink),(a[k],red)],[0,100,200,300],350,['Observed','ARIMA + Deep LSTM'],'Speed (km/h)')
ticks(284,[f'{a.Time_s.iloc[i]:.1f} s' for i in range(0,81,20)])
err=(a[k]-a.ObservedSpeed_kmh).abs()
chart(332,76,[(err,red)],[0,2,4,6],max(6,err.max()*1.08),['Absolute error'],'Error (km/h)')
ticks(423,[f'{a.Time_s.iloc[i]:.1f} s' for i in range(0,81,20)])
cap(446,f'Figure 4. Monza 2025, lap 10. We selected eight seconds around the largest one-step speed drop on the first scored lap. The two speed curves nearly coincide, yet the error reaches {err.max():.2f} km/h. This deliberately demanding example illustrates why a separate error plot matters.')
sub(514,'The choice of loss changes the answer')
table(532,['Race','Lowest MAE','MAE','RMSE of same model','Lowest RMSE'],[[names[i],M[A[i].idxmin()].split(' (')[0],f'{A[i].min():.3f}',f'{R[i][A[i].idxmin()]:.4f}',f'{R[i].min():.4f}'] for i in range(6)],[77,129,57,135,105],19.5,10)
cap(688,'Table 3. All values in km/h. RMSE is the square root of the mean squared error, so large misses count more heavily. In 2024 the ensemble achieved the lowest RMSE even though ARIMA + LSTM had the lowest MAE.')
para(751,'ARIMA led on all 48 French laps and 36 of 54 Spanish laps. At Silverstone both statistical baselines rounded to 0.498 km/h, ahead of the best neural hybrid at 0.621.')
head(6,'05   /   Alternative targets','Looking farther ahead')
para(114,'One-step models receive refreshed observations every 0.1 s. The encoder-decoder must issue ten forecasts from one history. We scored each horizon separately against the speed at the same future time, with the last input speed held constant for persistence.')
def horizon(i,model):return H[i].loc[H[i].Model==model].sort_values('HorizonSteps').MAE_kmh.values
chart(204,146,[(horizon(0,'Seq2Seq LSTM'),teal),(horizon(2,'Seq2Seq LSTM'),blue),(horizon(4,'Seq2Seq LSTM'),red),(horizon(4,'Persistence'),gray)],[0,5,10,15,20],22,['Monza 22','Monza 25','France 22','France persistence'],'MAE (km/h)')
ticks(366,[f'{i/10:.1f} s' for i in range(1,11)])
cap(389,'Figure 5. Seq2Seq at ten horizons. At one second, error rose to 5.57 km/h on the original test and 17.11 in France. The decoder still improved on French persistence at 20.45 km/h, but the cost of moving to an unfamiliar circuit grew with the horizon.')
sub(457,'A different task at 576 positions')
para(482,'The spatial model takes 24 features per position, including curvature, location, lap and tyres. Two 48-channel convolutions with kernel width nine and GELU extract local patterns. Joining them to the inputs gives 72 channels. A two-layer BiLSTM with 64 units per direction predicts a correction to the mean training profile.')
table(553,['Spatial MAE','M22','M24','M25','Spain','France','Britain'],[[n]+[f'{s[j]:.2f}' for s in S] for j,n in enumerate(['Spatial CNN-BiLSTM','Mean training profile'])],[155,55,55,55,57,62,64],23)
cap(643,'Table 4. Full-lap speed profiles in km/h on observed spatial targets. A shared percentage of lap distance can correspond to a straight at Monza and a corner elsewhere. The Monza mean therefore becomes a poor starting point on other layouts.')
para(721,'The network improved on its mean profile at Monza in 2022, but lost that advantage in both later races. A useful next test would replace the fixed profile with a prediction based on local curvature and distance to the next braking zone.')
head(7,'06   /   Discussion','What would generalisation require?')
para(118,'A strong result on another Monza race shows that the saved weights can remain useful across seasons for Hamilton. It leaves open how well they describe another driver. The change of telemetry provider, lap selection and race conditions also prevents us from attributing differences to the year alone.')
sub(206,'Separate circuit diversity from driver diversity')
flow(226,[('A   /   Reference','Hamilton, Monza'),('B   /   More tracks','Hamilton, many races'),('C   /   More drivers','driver ID as input')])
cap(298,'Figure 6. Proposed training comparisons. The move from A to B tests additional circuit experience. Comparing B with C on the same races isolates the benefit of pooling drivers more closely. Each comparison should reserve complete events for testing.')
para(367,'With one driver across many circuits, the model would see more braking distances, corner sequences and tyre conditions while retaining a consistent driving style. We hypothesise that this could improve both transfer and Hamilton-specific accuracy. A matched-size subset would help separate the effect of diversity from the effect of more samples.')
para(449,'Pooling all drivers might improve average accuracy while smoothing away individual habits. We would compare a shared model with and without a learned driver identifier, then test a small driver-specific output layer. For a driver absent from training, we would use an unknown-driver representation and report that case separately.')
sub(541,'A controlled Transformer experiment')
para(566,'We propose a compact Transformer [8] and a patch-based time-series variant [9]. Patches group adjacent samples so that attention can connect a braking onset to earlier changes in throttle. We would first hold the two-second input and forecast horizons fixed, then lengthen the history in a separate experiment.')
para(647,'Before model selection, we would reserve unseen races, unseen drivers and a final set containing both. We would compare ARIMA, the deep hybrid, the ensemble and the Transformers under the same data budget, with separate results for braking, acceleration and steady speed.')
cap(734,'Statistical plan. Repeat training with several seeds. Report paired differences by lap and uncertainty intervals resampled by race when enough races exist. Average races and drivers equally alongside sample-weighted scores.')
head(8,'07   /   Conclusions and sources','How low can the error go?')
para(118,'Across the three Monza evaluations, the best observed MAEs fell between 0.435 and 0.482 km/h. Sustaining an average below 0.4–0.5 km/h across unfamiliar races may prove difficult. This range describes an empirical challenge at 100 ms. It is neither a maximum error nor an established physical limit.')
para(205,'Even exceptionally skilled drivers make small adjustments from lap to lap. Traffic, grip changes, unexpected incidents and strategic decisions can alter the next input. We cannot assign the remaining error to human variability alone. Measurement resolution, interpolation and omitted context also affect the result. A replay using only raw observations available at forecast time would help quantify those effects.')
sub(310,'Conclusion and next steps')
para(336,'We would retain ARIMA as the reference for new circuits and test the deep hybrid alongside it. Our next experiment will combine several circuits and drivers, supply the reference driver’s identity to the model and compare recurrent networks with Transformers. We will continue working to reduce error while awaiting the supervising professor’s guidance on the next experimental priorities.')
sub(441,'References and research record')
refs=[
('FastF1 contributors. FastF1 telemetry, timing and session data.','github.com/theOehrly/Fast-F1'),
('OpenF1. Historical car, location, lap and stint data. Sessions 9590 and 9912.','openf1.org/docs/'),
('Hyndman & Athanasopoulos (2021). Forecasting: Principles and Practice, 3rd ed., ch. 9.','otexts.com/fpp3/arima.html'),
('Hochreiter & Schmidhuber (1997). Long Short-Term Memory. Neural Computation, 9, 1735–1780.','pubmed.ncbi.nlm.nih.gov/9377276/'),
('Bahdanau, Cho & Bengio (2015). Neural Machine Translation by Jointly Learning to Align and Translate.','arxiv.org/abs/1409.0473'),
('Sutskever, Vinyals & Le (2014). Sequence to Sequence Learning with Neural Networks.','arxiv.org/abs/1409.3215'),
('Beck et al. (2024). xLSTM: Extended Long Short-Term Memory.','arxiv.org/abs/2405.04517'),
('Vaswani et al. (2017). Attention Is All You Need.','arxiv.org/abs/1706.03762'),
('Nie et al. (2023). A Time Series is Worth 64 Words: Long-term Forecasting with Transformers.','arxiv.org/abs/2211.14730')]
for i,(v,url) in enumerate(refs):
 y=467+i*30;txt(46,y,f'[{i+1}]',9.8,'b',teal);txt(68,y,v,9.9,'r');txt(68,y+11,url,9,'b',blue);c.linkURL('https://'+url,(68,842-y-14,68+fm.stringWidth(url,'b',9),842-y),relative=0)
cap(751,'Reproducibility. Training and evaluation were separated in train_models.py and evaluate_models.py. We recomputed matched errors from archived predictions and the Silverstone evaluation, with no refitting. All reported race scores are project measurements.')
c.save()
print(A.round(4),R.round(4),S,err.max(),len(D[-1]),D[-1].LapNumber.nunique())

