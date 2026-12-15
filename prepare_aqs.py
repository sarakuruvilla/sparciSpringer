"""
Build a second-city data set from the US EPA Air Quality System (AQS) pre-generated hourly files
(https://aqs.epa.gov/aqsweb/airdata/download_files.html), in the format read by common.py.

  * PM2.5:  hourly_88101_<year>.zip  (FRM/FEM continuous monitors, ug/m3, local standard time)
  * Wind:   hourly_WIND_<year>.zip   (61103/61104 resultant speed/direction, else 61101/61102)

Steps: keep sites inside the city's bounding box, average co-located monitors (POCs) per hour,
keep the N sites with the most complete PM2.5 record, give each site the wind of the nearest
wind monitor, and write
    data/<city>/stations.csv      name,lat,lon,wind_site,wind_dist_km,pm_completeness
    data/<city>/<name>.csv        year,month,day,hour,PM2.5,WSPM,wd_deg   (hourly, gaps = blank)

Run once in Colab (needs internet; downloads ~1-2 GB for four years):
    python prepare_aqs.py --city losangeles
    SPARC_CITY=losangeles HORIZONS="1 6 12" SEEDS="7 17 27" bash run_all.sh
"""
import os, io, sys, zipfile, argparse, urllib.request
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = 'https://aqs.epa.gov/aqsweb/airdata/'
PRESETS = {
    # name: (lat_min, lat_max, lon_min, lon_max), years
    'losangeles': ((33.60, 34.30, -118.60, -117.20), (2016, 2017, 2018, 2019)),
    'saltlake':   ((40.10, 41.35, -112.25, -111.60), (2016, 2017, 2018, 2019)),
}
COLS = ['State Code', 'County Code', 'Site Num', 'Parameter Code', 'POC', 'Latitude', 'Longitude',
        'Date Local', 'Time Local', 'Sample Measurement', 'Units of Measure']
KNOT = 0.514444


def fetch(fname, cache):
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, fname)
    if not os.path.exists(path):
        print('downloading', fname, flush=True)
        urllib.request.urlretrieve(BASE + fname, path)
    return path


def read_box(zip_path, box, params=None):
    lat0, lat1, lon0, lon1 = box
    out = []
    with zipfile.ZipFile(zip_path) as z:
        name = [n for n in z.namelist() if n.endswith('.csv')][0]
        with z.open(name) as f:
            for ch in pd.read_csv(f, usecols=COLS, chunksize=1_000_000, low_memory=False,
                                  dtype={'State Code': str, 'County Code': str, 'Site Num': str}):
                ch = ch[(ch.Latitude.between(lat0, lat1)) & (ch.Longitude.between(lon0, lon1))]
                if params is not None:
                    ch = ch[ch['Parameter Code'].isin(params)]
                if len(ch):
                    out.append(ch)
    if not out:
        return pd.DataFrame(columns=COLS)
    df = pd.concat(out, ignore_index=True)
    df['site'] = (df['State Code'].str.zfill(2) + '-' + df['County Code'].str.zfill(3) + '-'
                  + df['Site Num'].str.zfill(4))
    df['time'] = pd.to_datetime(df['Date Local'] + ' ' + df['Time Local'].astype(str).str.slice(0, 2) + ':00',
                                format='%Y-%m-%d %H:%M')
    return df


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--city', default='losangeles', choices=list(PRESETS))
    ap.add_argument('--n_stations', type=int, default=12)
    ap.add_argument('--min_completeness', type=float, default=0.75)
    ap.add_argument('--cache', default=os.path.join(HERE, 'aqs_cache'))
    ap.add_argument('--zip_dir', default=None, help='use already-downloaded zip files from this folder')
    a = ap.parse_args()
    box, years = PRESETS[a.city]
    get = (lambda fn: os.path.join(a.zip_dir, fn)) if a.zip_dir else (lambda fn: fetch(fn, a.cache))

    pm, wind = [], []
    for y in years:
        pm.append(read_box(get(f'hourly_88101_{y}.zip'), box))
        wind.append(read_box(get(f'hourly_WIND_{y}.zip'), box, params=[61101, 61102, 61103, 61104]))
    pm, wind = pd.concat(pm), pd.concat(wind)
    index = pd.date_range(f'{years[0]}-01-01 00:00', f'{years[-1]}-12-31 23:00', freq='h')

    # ---- PM2.5: average POCs, drop clearly invalid values, rank sites by completeness
    v = pm['Sample Measurement'].astype(float)
    pm = pm[v > -5].assign(val=v[v > -5].clip(lower=0))
    P = pm.pivot_table(index='time', columns='site', values='val', aggfunc='mean').reindex(index)
    comp = P.notna().mean().sort_values(ascending=False)
    print('PM2.5 sites in box:', len(comp)); print(comp.round(3).to_string())
    keep = comp[comp >= a.min_completeness].index[:a.n_stations]
    if len(keep) < 6:
        sys.exit(f'only {len(keep)} sites reach {a.min_completeness:.0%} completeness; '
                 'lower --min_completeness or widen the box')
    loc = pm.groupby('site')[['Latitude', 'Longitude']].first()

    # ---- wind: resultant (61103/61104) preferred, scalar (61101/61102) otherwise; knots -> m/s
    def wseries(code_speed, code_dir):
        s = wind[wind['Parameter Code'] == code_speed].copy()
        d = wind[wind['Parameter Code'] == code_dir].copy()
        s['val'] = s['Sample Measurement'].astype(float) * np.where(
            s['Units of Measure'].str.contains('Knot', case=False), KNOT, 1.0)
        d['val'] = d['Sample Measurement'].astype(float)
        S = s.pivot_table(index='time', columns='site', values='val', aggfunc='mean').reindex(index)
        D = d.pivot_table(index='time', columns='site', values='val', aggfunc='first').reindex(index)
        return S, D
    S1, D1 = wseries(61103, 61104)
    S2, D2 = wseries(61101, 61102)
    WS = S1.combine_first(S2); WD = D1.combine_first(D2)
    wcomp = (WS.notna() & WD.reindex(columns=WS.columns).notna()).mean()
    wsites = wcomp[wcomp >= 0.5].index
    wloc = wind.groupby('site')[['Latitude', 'Longitude']].first().loc[wsites]
    if not len(wsites):
        sys.exit('no wind monitor with >= 50% completeness in the box')

    out = os.path.join(HERE, 'data', a.city)
    os.makedirs(out, exist_ok=True)
    rows = []
    for s in keep:
        la, lo = loc.loc[s]
        dist = haversine_km(la, lo, wloc.Latitude.values, wloc.Longitude.values)
        w = wsites[int(np.argmin(dist))]
        name = 'S' + s.replace('-', '')
        df = pd.DataFrame({'year': index.year, 'month': index.month, 'day': index.day, 'hour': index.hour,
                           'PM2.5': P[s].values, 'WSPM': WS[w].values, 'wd_deg': WD[w].values % 360})
        df.to_csv(os.path.join(out, f'{name}.csv'), index=False)
        rows.append(dict(name=name, lat=la, lon=lo, aqs_site=s, wind_site=w,
                         wind_dist_km=round(float(dist.min()), 1), pm_completeness=round(float(comp[s]), 3)))
    st = pd.DataFrame(rows)
    st.to_csv(os.path.join(out, 'stations.csv'), index=False)
    print('\nwritten to', out); print(st.to_string(index=False))


if __name__ == '__main__':
    main()
