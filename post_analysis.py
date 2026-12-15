"""
Post-hoc analyses on forecasts already saved in results_rev/ (no retraining needed).

1. Episode skill: for each threshold (default 75 and 150 ug/m3, boundaries of China's PM2.5
   AQI sub-index bands, HJ 633-2012), treat "forecast >= threshold" as a warning and report
   POD (hit rate), FAR (false-alarm ratio) and CSI (critical success index) on observed hours.
2. Transport stratification: splits scored test hours into "transport" hours (wind speed
   >= --ws_min m/s AND at least one neighbour upwind with cos(alignment) >= --align_min) and
   all other hours, and reports RMSE per model in each stratum. If wind-conditioned attention
   works as claimed, its advantage over the GRU should be larger in transport hours.
3. Error by concentration regime (observed PM2.5 tertiles of the test set).

Neural models are seed-averaged (ensemble forecast), as in dm_test.py.

usage:
  python post_analysis.py                      # every station/horizon found in results_rev/
  python post_analysis.py --station Dongsi --horizon 1
Writes results_rev/episode_skill.csv, transport_strata.csv, regime_rmse.csv
"""
import os, sys, glob, re, argparse
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common  # noqa: E402

sys.path.insert(0, HERE)
import common  # noqa: E402
RES = common.RESULTS_DIR


def load(station, horizon):
    out = {}
    for f in glob.glob(os.path.join(RES, f'{station}_h{horizon}_*.npz')):
        m = re.match(rf'{station}_h{horizon}_([a-z0-9_]+?)(?:_s(\d+))?\.npz$', os.path.basename(f))
        if not m:
            continue
        z = np.load(f)
        out.setdefault(m.group(1), []).append(z)
    fc = {}
    ref = None
    for model, zs in out.items():
        fc[model] = np.mean([z['pred_test'] for z in zs], axis=0)
        ref = zs[0]
    return fc, ref


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else np.nan


def episode(y, p, thr):
    obs, fc = y >= thr, p >= thr
    hits = int(np.sum(obs & fc)); miss = int(np.sum(obs & ~fc)); fa = int(np.sum(~obs & fc))
    pod = hits / (hits + miss) if hits + miss else np.nan
    far = fa / (hits + fa) if hits + fa else np.nan
    csi = hits / (hits + miss + fa) if hits + miss + fa else np.nan
    return dict(n_events=int(obs.sum()), POD=pod, FAR=far, CSI=csi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--station'); ap.add_argument('--horizon', type=int)
    ap.add_argument('--thresholds', default='75,150')
    ap.add_argument('--ws_min', type=float, default=2.0)
    ap.add_argument('--align_min', type=float, default=0.7)
    a = ap.parse_args()
    thrs = [float(t) for t in a.thresholds.split(',')]

    combos = set()
    for f in glob.glob(os.path.join(RES, '*.npz')):
        m = re.match(r'(.+)_h(\d+)_', os.path.basename(f))
        if m:
            combos.add((m.group(1), int(m.group(2))))
    if a.station:
        combos = {c for c in combos if c[0] == a.station}
    if a.horizon:
        combos = {c for c in combos if c[1] == a.horizon}

    ep_rows, tr_rows, rg_rows = [], [], []
    for station, h in sorted(combos):
        fc, z = load(station, h)
        if not fc:
            continue
        y, mask, t0 = z['y_test'], z['mask_test'].astype(bool), z['t0_test']
        d = common.build_dataset(local=station, horizon=h)
        idx = np.searchsorted(d['t0'], t0)
        align = d['X_neigh'][idx, :, 2]               # cos(wind dir - bearing), per neighbour
        ws = d['X_neigh'][idx, 0, 4]
        transport = (ws >= a.ws_min) & (align.max(axis=1) >= a.align_min)
        tert = np.quantile(y[mask], [1 / 3, 2 / 3])
        regime = np.digitize(y, tert)
        for model, p in fc.items():
            e = p - y
            for thr in thrs:
                ep_rows.append(dict(station=station, horizon=h, model=model, threshold=thr,
                                    **episode(y[mask], p[mask], thr)))
            for name, sel in (('transport', transport), ('other', ~transport)):
                s = sel & mask
                tr_rows.append(dict(station=station, horizon=h, model=model, stratum=name,
                                    n=int(s.sum()), rmse=rmse(e[s])))
            for k, name in enumerate(('low', 'mid', 'high')):
                s = (regime == k) & mask
                rg_rows.append(dict(station=station, horizon=h, model=model, regime=name,
                                    n=int(s.sum()), rmse=rmse(e[s])))

    for rows, fn in ((ep_rows, 'episode_skill.csv'), (tr_rows, 'transport_strata.csv'),
                     (rg_rows, 'regime_rmse.csv')):
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(RES, fn), index=False)
        print(f'\n== {fn} ==')
        if len(df):
            print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
