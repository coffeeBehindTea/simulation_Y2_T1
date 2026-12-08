"""COMP0212: Base ODE + six INDEPENDENT (parallel) factor fits.

Run: python parallel_ode_only.py
Input: combined_courses.csv (94 final rows), RAI_attendance_clean_96.csv,
       UCL_East_class_weather.csv (96 rows each; match only final 94).
Output: Parallel_Results/; no multi-factor combination fitting in this script.
Requires: numpy, scipy, matplotlib.
"""
from __future__ import annotations
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit, minimize
from scipy.special import expit, logit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'Parallel_Results'
OUT.mkdir(exist_ok=True)
COURSES = ['COMP0206', 'COMP0207', 'COMP0208', 'COMP0209']
CUTOFF_HOUR = 12
FACTOR_KEYS = ['Course', 'Sunny', 'Rain', 'Temperature', 'Afternoon', 'Exam_Distance']


def read_csv(file):
    with (ROOT / file).open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def write_csv(file, rows, names):
    with (OUT / file).open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def key_from_att(r):
    return (r['Date String'], r['Course'], int(r['Start Time'].split(':')[0]) >= CUTOFF_HOUR)


def key_from_weather(r, by_module):
    return (r['Date String'], by_module[r['Module']], int(r['Start Time'].split(':')[0]) >= CUTOFF_HOUR)


def index_unique(rows, key_fn, label):
    indexed = {}
    for row in rows:
        k = key_fn(row)
        if k in indexed:
            raise ValueError(f'Duplicate {label} join key {k!r}. Check date/course/time mapping.')
        indexed[k] = row
    return indexed


def load_and_match():
    factors = read_csv('combined_courses.csv')
    attendance = read_csv('RAI_attendance_clean_96.csv')
    weather = read_csv('UCL_East_class_weather.csv')
    if len(factors) != 94:
        raise ValueError(f'Expected final 94 factor rows, saw {len(factors)}; review data before running.')
    if len(attendance) != 96 or len(weather) != 96:
        raise ValueError('Expected 96 original attendance and hourly-weather rows for controlled 94-row matching.')
    by_module = {r['Module']: r['Course'] for r in attendance}
    ai = index_unique(attendance, key_from_att, 'attendance')
    wi = index_unique(weather, lambda r: key_from_weather(r, by_module), 'weather')
    merged = []
    for f in factors:
        course_ones = [c for c in COURSES if f[c] == '1']
        if len(course_ones) != 1:
            raise ValueError(f'Expected exactly one course=1 on {f["course_date"]}, got {course_ones}')
        course = course_ones[0]
        morning, afternoon = int(f['morning']), int(f['afternoon'])
        if morning + afternoon != 1:
            raise ValueError('Morning/Afternoon must be exactly one of 0/1')
        key = (f['course_date'], course, bool(afternoon))
        if key not in ai or key not in wi:
            raise ValueError(f'Cannot uniquely match course/date/time: {key}. No fuzzy matching performed.')
        a, w = ai[key], wi[key]
        attended = int(a['Attended'])
        total = int(a['Total'])
        if not (0 <= attended <= total and total > 0):
            raise ValueError(f'Invalid attendance count for {key}')
        rain_bool = w['rain_at_start_hour'].strip().lower()
        if rain_bool not in ('true', 'false'):
            raise ValueError(f'Missing/unknown rain_at_start_hour for {key}: {rain_bool}')
        rain_num = float(w['rain'])
        if bool(rain_num > 0) != (rain_bool == 'true'):
            raise ValueError(f'Weather rain flag mismatch for {key}')
        for flag in ('sunny', 'afternoon'):
            if f[flag] not in ('0', '1'):
                raise ValueError(f'Invalid 0/1 value for {flag}: {f[flag]}')
        start = datetime.strptime(f['course_date'] + ' ' + a['Start Time'], '%Y-%m-%d %H:%M')
        merged.append(dict(
            course_date=f['course_date'], start_time=a['Start Time'], session_time=start,
            course=course, module=a['Module'], class_id=a['Class Id'],
            teaching_week=int(a['Teaching Week Number']), attended=attended, total=total,
            actual_rate=attended / total, sunny=int(f['sunny']), rain=int(rain_bool == 'true'),
            rain_mm=rain_num, temperature=float(f['feels_like_temperature_c']),
            afternoon=afternoon, classes_until_exam=float(f['classes_until_exam'])
        ))
    if len({r['class_id'] for r in merged}) != 94:
        raise ValueError('Matched duplicate attendance Class Id; check final factor CSV')
    merged.sort(key=lambda r: (r['session_time'], r['course'], r['class_id']))
    return merged


def ode(t, a0, aeq, k):
    return aeq + (a0 - aeq) * np.exp(-k * t)


def baseline_fit(train):
    weeks = sorted({r['teaching_week'] for r in train})
    pooled = []
    for week in weeks:
        bucket = [r for r in train if r['teaching_week'] == week]
        pooled.append(sum(x['attended'] for x in bucket) / sum(x['total'] for x in bucket))
    fit, _ = curve_fit(ode, np.array(weeks, float)-1, np.array(pooled),
                       p0=[0.8, 0.3, 0.2], bounds=([0,0,0], [1,1,2]), maxfev=20000)
    return tuple(float(x) for x in fit)


def matrix_for(rows, kind, temp_center):
    if kind == 'Course':
        return np.array([[float(r['course'] == c) for c in COURSES] for r in rows], float), COURSES
    feature = {'Sunny': 'sunny', 'Rain': 'rain', 'Temperature': 'temperature',
               'Afternoon': 'afternoon', 'Exam_Distance': 'classes_until_exam'}[kind]
    x = np.array([r[feature] for r in rows], float)
    if kind == 'Temperature':
        x -= temp_center
    return x[:,None], [feature]


def fit_factor(train, kind, params, temp_center):
    x, names = matrix_for(train, kind, temp_center)
    y = np.array([r['attended'] for r in train], float)
    n = np.array([r['total'] for r in train], float)
    base_p = np.clip(ode(np.array([r['teaching_week']-1 for r in train],float), *params), 1e-7, 1-1e-7)
    zbase = logit(base_p)
    def loss(beta):
        p = np.clip(expit(zbase + x @ beta), 1e-12, 1-1e-12)
        return -float(np.sum(y * np.log(p) + (n-y) * np.log(1-p)))
    res = minimize(loss, np.zeros(len(names)), method='BFGS', options={'maxiter':2000, 'gtol':1e-5})
    # BFGS can report precision-loss despite converging for quasi-binomial likelihood;
    # retry with a robust constrained optimizer if needed.
    if not res.success:
        res = minimize(loss, np.zeros(len(names)), method='L-BFGS-B', options={'maxiter':2000, 'ftol':1e-12})
    if not res.success:
        raise RuntimeError(f'Optimization failed for {kind}: {res.message}')
    return {name:float(b) for name,b in zip(names,res.x)}


def predictions(rows, kind, fitted, params, temp_center):
    pbase = np.clip(ode(np.array([r['teaching_week']-1 for r in rows],float), *params), 1e-7, 1-1e-7)
    if kind == 'Baseline': return pbase
    x, names = matrix_for(rows, kind, temp_center)
    beta = np.array([fitted[n] for n in names])
    return expit(logit(pbase) + x @ beta)


def scores(rows, model_pred, week_filter):
    ix = np.array([week_filter(r['teaching_week']) for r in rows], dtype=bool)
    true = np.array([r['actual_rate'] for r in rows], float)[ix]
    pred = np.asarray(model_pred)[ix]
    if len(true) == 0: raise ValueError('No test rows available')
    err = true - pred
    return dict(MAE=float(np.mean(np.abs(err))), RMSE=float(np.sqrt(np.mean(err**2))), n_sessions=int(ix.sum()))


def plot_model(rows, kind, pred, filename, baseline=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True)
    for ax, course in zip(axes.flat, COURSES):
        ix = [i for i,r in enumerate(rows) if r['course'] == course]
        dates = [rows[i]['session_time'] for i in ix]
        obs = [rows[i]['actual_rate'] for i in ix]
        ax.scatter(dates, obs, s=29, c='#202a35', label='Observed session', zorder=4)
        if baseline is not None:
            ax.plot(dates, [baseline[i] for i in ix], '--', color='#888888', alpha=.8, label='Baseline ODE')
        ax.plot(dates, [pred[i] for i in ix], '-o', color='#1976ad', markersize=3.5, linewidth=1.3,
                label='Model prediction (session-by-session)')
        ax.axvline(datetime(2026,3,9), color='#c77746', ls=':', label='Week 9 (test)')
        ax.set_title(f'{course} — {rows[ix[0]]["module"]}', fontsize=9.5)
        ax.set_ylim(0,1.04)
        ax.grid(alpha=.2)
        ax.set_ylabel('Recorded attendance proportion')
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
        ax.tick_params(axis='x',rotation=25)
        ax.legend(fontsize=6.7,loc='best')
    fig.suptitle('Baseline ODE' if kind=='Baseline' else f'Parallel: Baseline ODE + {kind} ONLY',fontsize=14)
    fig.text(.5,.01,'Lines connect predictions at scheduled sessions; they are not a continuous ODE trajectory.',
             ha='center',fontsize=9,color='#555555')
    fig.tight_layout(rect=[0,.025,1,.95])
    fig.savefig(OUT/filename,dpi=190,bbox_inches='tight')
    plt.close(fig)


def main():
    rows=load_and_match()
    train=[r for r in rows if r['teaching_week']<=8]
    test=[r for r in rows if r['teaching_week']>=9]
    if len(train)+len(test)!=94 or len(train)==0 or len(test)==0:
        raise ValueError('Teaching week split inconsistent')
    temp_center=float(np.mean([r['temperature'] for r in train]))
    params=baseline_fit(train)
    print(f'FINAL DATA: {len(rows)} sessions; train Weeks 1-8: {len(train)}; test Weeks 9-10: {len(test)}')
    print('Counts by course:',dict(Counter(r['course'] for r in rows)))
    print('Sunny counts:',dict(Counter(r['sunny'] for r in rows)))
    print('Rain-at-start counts:',dict(Counter(r['rain'] for r in rows)))
    print(f'Baseline A0={params[0]:.8f}, Aeq={params[1]:.8f}, k={params[2]:.8f}')
    print(f'Training-only mean temperature for centering = {temp_center:.5f} C')
    coefficient_rows=[]
    all_predictions={}
    metrics=[]
    spec={'model_form':'p = sigmoid(logit(ODE(week-1)) + factor_design @ coefficients)',
          'ODE':{'A0':params[0],'A_eq':params[1],'k':params[2],
                 'definition':'A_eq + (A0-A_eq)*exp(-k*(teaching_week-1))'},
          'training':'Teaching Weeks 1-8 only',
          'holdout':'Teaching Weeks 9-10 only (not used to select combinations)',
          'course_columns':COURSES,'temperature_center_train_C':temp_center,
          'rain_definition':'UCL_East_class_weather.csv rain_at_start_hour True; same as start-hour rain > 0 mm',
          'afternoon_definition':'Class start hour >= 12:00',
          'exam_distance_warning':'classes_until_exam is used exactly as supplied; zero may mean not applicable, not necessarily an exam today',
          'models':{},'IMPORTANT':'Independent factor coefficients are NOT jointly fitted and should NOT be blindly added together.'}
    for kind in ['Baseline']+FACTOR_KEYS:
        fit={} if kind=='Baseline' else fit_factor(train,kind,params,temp_center)
        pr=predictions(rows,kind,fit,params,temp_center)
        all_predictions[kind]=pr
        metric=scores(rows,pr,lambda w:w>=9)
        metrics.append({'model':kind,'MAE':metric['MAE'],'RMSE':metric['RMSE'],'n_test':metric['n_sessions']})
        spec['models'][kind]={'coefficients':fit,'holdout_MAE':metric['MAE'],'holdout_RMSE':metric['RMSE']}
        for key,val in fit.items():
            coefficient_rows.append({'model':kind,'feature':key,'coefficient_log_odds':val,
                                     'exp_coefficient_odds_ratio':float(np.exp(val)),
                                     'interpretation_unit':('per 1 C above training mean' if kind=='Temperature' else
                                                            'per 1 additional class' if kind=='Exam_Distance' else
                                                            'relative to afternoon=0' if kind=='Afternoon' else
                                                            'relative to feature=0' if kind in ('Sunny','Rain') else
                                                            'course-specific offset from shared baseline')})
        filename=f'{1+len(metrics)-1:02d}_{kind}_4_courses.png'
        plot_model(rows,kind,pr,filename,all_predictions.get('Baseline') if kind!='Baseline' else None)
        print(f'{kind:15s}  MAE={metric["MAE"]:.5f}  RMSE={metric["RMSE"]:.5f}  betas={fit}')

    outrows=[]
    for i,r in enumerate(rows):
        data={k: r[k] for k in ('course_date','start_time','course','module','class_id','teaching_week',
                                'attended','total','actual_rate','sunny','rain','rain_mm','temperature',
                                'afternoon','classes_until_exam')}
        for kind,pr in all_predictions.items():
            data['prediction_'+kind]=float(pr[i])
        data['split']='train' if r['teaching_week']<=8 else 'test'
        outrows.append(data)
    write_csv('session_predictions.csv',outrows,list(outrows[0]))
    write_csv('parallel_factor_coefficients.csv',coefficient_rows,
              ['model','feature','coefficient_log_odds','exp_coefficient_odds_ratio','interpretation_unit'])
    write_csv('holdout_model_comparison.csv',metrics,['model','MAE','RMSE','n_test'])
    with (OUT/'model_parameters.json').open('w',encoding='utf-8') as h:json.dump(spec,h,indent=2,ensure_ascii=False)
    fig,ax=plt.subplots(figsize=(10,5))
    pos=np.arange(len(metrics))
    ax.barh(pos-.18,[x['MAE'] for x in metrics],.35,label='MAE')
    ax.barh(pos+.18,[x['RMSE'] for x in metrics],.35,label='RMSE')
    ax.set_yticks(pos,[x['model'] for x in metrics]);ax.invert_yaxis();ax.set_xlabel('Error on individual held-out sessions (lower is better)')
    ax.set_title('Parallel models — Week 9–10 holdout');ax.grid(axis='x',alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(OUT/'08_Parallel_Model_Comparison.png',dpi=190);plt.close(fig)
    print('\nSaved 8 images, 3 CSV files and 1 JSON to:',OUT)

if __name__ == '__main__':main()
