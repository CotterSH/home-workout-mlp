"""Per-clip feature summary in physical / relative units for error inspection."""
import csv
import numpy as np
from utils.clips import clips,processed_path,save_rows,RESULTS,raw_path
from utils.model import design, signals

def main():
    audit=[]
    tilt_rows=[]
    for r in clips():
        with np.load(raw_path(r)) as data:
            raw=data['xyz']
            good=np.isfinite(raw).all(axis=(1,2))
        x=np.load(processed_path(r))
        if r['name']=='v_JumpingJack_g13_c01':
            before=signals(raw)[:,3]
            after=signals(x)[:,3]
            for i in range(len(x)):
                tilt_rows.append(dict(frame_0_based=i,detected=int(good[i]),
                    raw_tilt_deg=round(float(before[i]),5) if good[i] else '',
                    processed_tilt_deg=round(float(after[i]),5)))
        windows=design(x,'arm5')
        feature=np.mean(windows,axis=0)*[180,180,2,180,180]
        audit.append(dict(video=r['name'],split=r['split'],frames=len(good),tracked=int(good.sum()),windows=len(windows),
          **{key:round(float(value),4) for key,value in zip(
            ('knee_range_deg','elbow_range_deg','ankle_gap_range','tilt_deg','upper_arm_p90_deg'),feature)}))
    save_rows(RESULTS/'feature_audit.csv',audit)
    save_rows(RESULTS/'g13_tilt.csv',tilt_rows)

    # Count repeated seed/video predictions as validation events, not new clips.
    with (RESULTS/'cv_predictions.csv').open(encoding='utf8') as f:
        predictions=list(csv.DictReader(f))
    breakdown=[]
    for model in dict.fromkeys(row['variant'] for row in predictions):
        for correct in (True, False):
            group=[r for r in predictions if r['variant']==model
                   and (r['predicted']==r['actual'])==correct]
            if not group:
                continue
            breakdown.append(dict(model=model,correct=correct,n=len(group),
                mean_true_probability=round(float(np.mean([float(r[r['actual']]) for r in group])),7),
                mean_loss=round(float(np.mean([float(r['nll']) for r in group])),7)))
    save_rows(RESULTS/'cv_loss_breakdown.csv',breakdown)

if __name__=='__main__':
    main()
