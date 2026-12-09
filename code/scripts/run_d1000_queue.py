#!/usr/bin/env python3
"""Rerun every FLORES-200 and proverb analysis of the manuscript with a TF-IDF cap of
d = 1000, writing to runs_d1000/ in the layout of runs/ (the d = 200 results are not
touched). Jobs run in parallel, single-threaded, with dependencies; a job whose output
exists is skipped, so the queue can be restarted.

usage: run_d1000_queue.py [-j 9]
"""
import argparse, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
R = 'runs_d1000'
LANGS = ['yoruba', 'isizulu', 'hausa', 'amharic', 'swahili', 'igbo']
PY = os.path.expanduser('~/abbey/bin/python')
S = 'code/scripts'
ENV = dict(os.environ, TFIDF_DIM='1000', RUNS=R, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           VECLIB_MAXIMUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
FAITH = '--n-queries 0 --shap-nsamples 20000 --lime-widths 0.25 --shap-repeats 1'


def jobs():
    J = []      # (name, output, command, deps); listed longest first within a stage
    add = lambda n, o, c, d=(): J.append((n, o, c, tuple(d)))
    for l in LANGS:
        add(f'diag_{l}', f'{R}/diagnosis/flores_{l}.json',
            f'{S}/run_cca_diagnosis.py --langs {l} --dim 1000 -o {R}/diagnosis/flores_{l}.json')
    for s in range(15):
        for l in LANGS:
            add(f'abl_{l}_{s}', f'{R}/xai/ablation/parts/flores_{l}_s{s}.json',
                f'{S}/run_xai_ablation.py --langs {l} --seeds {s} --topk 10 20 50 100 '
                f'-o {R}/xai/ablation/parts/flores_{l}_s{s}.json')
    for s in range(15):
        for l in LANGS:
            add(f'sweep_{l}_{s}', f'{R}/xai/regsweep/parts/flores_{l}_s{s}.json',
                f'{S}/run_reg_sweep.py --langs {l} --seeds {s} -o {R}/xai/regsweep/parts/flores_{l}_s{s}.json')
            add(f'faith_{l}_{s}', f'{R}/xai/e6e7/flores_{l}_s{s}.json',
                f'{S}/run_xai_faithfulness.py --lang {l} --seed {s} --model both {FAITH} '
                f'-o {R}/xai/e6e7/flores_{l}_s{s}.json')
            add(f'e1_{l}_{s}', f'{R}/xai/e1/flores_{l}_s{s}.json',
                f'{S}/run_xai_exact.py --lang {l} --seed {s} -o {R}/xai/e1/flores_{l}_s{s}.json')
            add(f'faithr_{l}_{s}', f'{R}/xai/e6e7_ridge/flores_{l}_s{s}.json',
                f'{S}/run_xai_faithfulness.py --lang {l} --seed {s} --model ridge {FAITH} '
                f'-o {R}/xai/e6e7_ridge/flores_{l}_s{s}.json', [f'diag_{l}'])
    for l in LANGS:
        add(f'ridgexai_{l}', f'{R}/xai/ridge/flores_{l}.json',
            f'{S}/run_ridge_xai.py --langs {l} --topk 10 20 50 100 -o {R}/xai/ridge/flores_{l}.json', [f'diag_{l}'])
        add(f'enc_{l}', f'{R}/encoders/eval_flores_{l}.json',
            f'{S}/run_encoder_eval.py --langs {l} -o {R}/encoders/eval_flores_{l}.json')
        add(f'mabl_{l}', f'{R}/xai/ablation/flores_{l}.json',
            f'{S}/merge_parts.py ablation {l} {R}/xai/ablation/flores_{l}.json '
            + ' '.join(f'{R}/xai/ablation/parts/flores_{l}_s{s}.json' for s in range(15)),
            [f'abl_{l}_{s}' for s in range(15)])
        add(f'msweep_{l}', f'{R}/xai/regsweep/flores_{l}.json',
            f'{S}/merge_parts.py sweep {l} {R}/xai/regsweep/flores_{l}.json '
            + ' '.join(f'{R}/xai/regsweep/parts/flores_{l}_s{s}.json' for s in range(15)),
            [f'sweep_{l}_{s}' for s in range(15)])
    add('enc_adage', f'{R}/encoders/eval_adage.json', f'{S}/run_encoder_eval.py --corpus adage -o {R}/encoders/eval_adage.json')
    add('dedup_adage', f'{R}/adage_dedup.json', f'{S}/run_adage_dedup.py {R}/adage_dedup.json')
    add('abl_adage', f'{R}/xai/ablation/adage_yoruba.json',
        f'{S}/run_xai_ablation.py --corpus adage --langs yoruba -k 30 -o {R}/xai/ablation/adage_yoruba.json')
    add('spectral', f'{R}/spectral_bound.json', f'{S}/run_spectral_bound.py {R}/spectral_bound.json')
    add('flores7', f'{R}/flores_main.json', f'{S}/run_flores.py -o {R}/flores_main.json')
    add('analyse_diag', f'{R}/diagnosis/summary.json',
        f'{S}/analyse_cca_diagnosis.py -o {R}/diagnosis/summary.json', [f'diag_{l}' for l in LANGS])
    add('aggregate', f'{R}/xai/summary.json', f'{S}/aggregate_xai.py -o {R}/xai/summary.json',
        [f'{p}_{l}_{s}' for p in ('e1', 'faith', 'faithr') for l in LANGS for s in range(15)])
    return J


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('-j', type=int, default=9)
    ap.add_argument('--skip', nargs='*', default=[], help='jobs to leave out (e.g. one already running)')
    a = ap.parse_args()
    os.chdir(ROOT)
    J = [j for j in jobs() if j[0] not in a.skip]
    done = {n for n, o, _, _ in J if os.path.exists(o)}
    failed, running, pending = set(), {}, [j for j in J if j[0] not in done]
    log = open(f'{R}/queue{"_" + "_".join(a.skip) if a.skip else ""}.log', 'a')
    say = lambda m: (log.write(time.strftime('%H:%M:%S ') + m + '\n'), log.flush())
    say(f'start: {len(pending)} jobs pending, {len(done)} already done')
    while pending or running:
        for n, (p, f, t0) in list(running.items()):
            if p.poll() is not None:
                f.close(); del running[n]
                (done if p.returncode == 0 else failed).add(n)
                say(f'{"done" if p.returncode == 0 else "FAILED"} {n} ({time.time()-t0:.0f}s)'
                    f'  [{len(done)} done, {len(failed)} failed, {len(pending)} pending]')
        for j in list(pending):
            if len(running) >= a.j:
                break
            n, o, c, d = j
            if any(x in failed for x in d):
                pending.remove(j); failed.add(n); say(f'SKIPPED {n} (dependency failed)'); continue
            if all(x in done for x in d):
                pending.remove(j)
                os.makedirs(os.path.dirname(o), exist_ok=True)
                f = open(o[:-5] + '.log', 'w')
                running[n] = (subprocess.Popen([PY] + c.split(), stdout=f, stderr=subprocess.STDOUT, env=ENV), f, time.time())
                say(f'start {n}')
        time.sleep(5)
    say(f'finished: {len(done)} done, {len(failed)} failed: {sorted(failed)}')
