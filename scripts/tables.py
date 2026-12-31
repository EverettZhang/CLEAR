"""Build the seven replay tables separately from the manuscript."""
import csv
import numpy as np

from src.controls import MAIN_CONTROLS, EXTRA
from src.report import METHODS, TASKS, GROUPS, PAPER

T = PAPER / 'rendered/tables'
labels={'Cost-aware routing':'Empirical grid','Worst-case loss':'CRC (envelope)',
        'Budget-transfer cascade':'Budget transfer',
        'CLEAR':r'\plusmethod{}','CLEAR-Balance':r'\balmethod{}','CLEAR-Pro':r'\promethod{}'}
show=lambda m:labels.get(m,m)

def read(name):
    with (PAPER / (name + '.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

val={(r['task'],r['method']):r for r in read('summary')}
num=lambda s:float(s) if s!='NA' else np.nan
fmt=lambda v:'--' if not np.isfinite(v) else f'{v:.2f}'
row=lambda fields:' & '.join(map(str,fields))+r' \\'
methods = (*MAIN_CONTROLS,*METHODS)

def main_table(destination=T/'exp_main.tex'):
    methods = [m for m in (*MAIN_CONTROLS,*METHODS) if m not in
               ('Sampling Repetition','Learn then Test','Global-CRC')]
    task_order = ('FinQA','FinanceBench','HotpotQA','SST-2','AGNews')
    short_task = {'FinQA':'FinQA','FinanceBench':'FinB.','HotpotQA':'Hotpot','SST-2':'SST-2','AGNews':'AG News'}
    detail = read('by_setting')
    scores, min_h, violations = {}, {}, {}
    for m in methods:
        m_rows = [r for r in detail if r['method']==m]
        by_s_h, by_t_h = {}, {}
        violations[m] = 0
        for r in m_rows:
            a,b = float(r['Rev']),float(r['Tok'])
            h = 2*a*b/(a+b) if a+b else 0.
            by_s_h.setdefault(r['setting'],[]).append(h)
            by_t_h.setdefault(r['task'],[]).append(h)
            violations[m] += int(any(float(r[k])>limit+1e-10 for k,limit in zip('EAB',(10,3,3))))
        scores[m] = float(np.mean([np.mean(z) for z in by_s_h.values()]))
        min_h[m] = min(float(np.mean(by_t_h[t])) for t in task_order)
    # Full-batch counts per 1,000 questions (audited items included inside Rev.).
    rates = {}
    for m in methods:
        groups = {}
        for r in detail:
            if r['method'] != m:
                continue
            n = TASKS[r['task']][0]
            rel,err = float(r['releases']),float(r['errors'])
            groups.setdefault(r['setting'],[]).append(np.array([rel-err,err,n-rel])*1000/n)
        rates[m] = np.mean([np.mean(g,axis=0) for g in groups.values()],axis=0)

    bar_w = 60.0
    spec = (r'@{}w{l}{64pt}w{c}{25pt}w{c}{24pt}w{c}{25pt}w{c}{24pt}w{c}{29pt}'
            r'w{c}{6pt}w{c}{25pt}w{c}{24pt}w{c}{26pt}w{c}{23pt}'
            r'w{c}{6pt}w{r}{29pt}w{r}{33pt}w{r}{26pt}w{c}{6pt}w{r}{60pt}@{}')
    groups_hdr = {
        0: r'Uncontrolled routing baselines (no finite-sample risk guarantee)',
        3: r'Risk-controlled baselines',
        6: r'\textnormal{\textsc{Clear}} family (ours)',
    }
    axis_top = (r'\smash{\raisebox{-0.9pt}{\shortstack[l]{'
                r'\hbox to 60.0pt{\makebox[0pt][l]{\mtAxis{0}}\hfill\makebox[0pt][c]{\mtAxis{500}}\hfill\makebox[0pt][r]{\mtAxis{1,000}}}\\[-1.6pt]'
                r'\hbox to 60.0pt{\textcolor{tbTick}{\rule{0.4pt}{1.7pt}}\hfill\textcolor{tbTick}{\rule{0.4pt}{1.7pt}}\hfill\textcolor{tbTick}{\rule{0.4pt}{1.7pt}}}}}}')
    def bold_best(x, vals, fmt_str='{:.2f}', pick='max'):
        target = max(vals) if pick=='max' else min(vals)
        s = fmt_str.format(x)
        return r'\textbf{'+s+'}' if s==fmt_str.format(target) else s
    lines = [
        r'% Keep the adjacent single-column floats in separate columns on the main-table page.',
        r'\setcounter{topnumber}{1}',
        r'\begin{table*}[t]',
        r'\begingroup',
        r'\centering',
        r'\definecolor{tbTeal}{HTML}{00796B}',
        r'\definecolor{tbRust}{HTML}{B54E20}',
        r'\definecolor{tbReview}{HTML}{D0D6DC}',
        r'\definecolor{tbTick}{HTML}{6E7781}',
        r'\newcommand{\mtSub}[1]{{\fontsize{7.2}{8.4}\selectfont #1}}',
        r'\newcommand{\mtAxis}[1]{{\fontsize{6.3}{7.0}\selectfont\color{tbTick}#1}}',
        r'\newcommand{\mtMark}[2]{{\textcolor{#1}{\raisebox{0.5pt}{\rule{3.7pt}{3.7pt}}}\hspace{1.3pt}\mtSub{#2}}}',
        r'\newcommand{\mtBar}[3]{\leavevmode\hbox{\textcolor{tbTeal}{\rule{#1pt}{5.5pt}}\textcolor{tbRust}{\rule{#2pt}{5.5pt}}\textcolor{tbReview}{\rule{#3pt}{5.5pt}}}}',
        r'\fontsize{7.95}{9.4}\selectfont',
        r'\setlength{\tabcolsep}{0pt}',
        r'\setlength{\aboverulesep}{1.2pt}',
        r'\setlength{\belowrulesep}{1.2pt}',
        r'\renewcommand{\arraystretch}{1.14}',
        r'\begin{tabular}{'+spec+'}',
        r'\toprule',
        r' & \multicolumn{5}{c}{\textbf{Release accuracy (\%)}} & & \multicolumn{4}{c}{\textbf{Overall}} & & \multicolumn{5}{c}{\textbf{Outcomes per 1,000 questions}} \\',
        r'\cmidrule(lr){2-6}\cmidrule(lr){8-11}\cmidrule(l){13-17}',
        (r'\multirow{-2}{*}{\textbf{Method}} & '+' & '.join(r'\mtSub{'+short_task[t]+'}' for t in task_order)
         +r' & & \mtSub{Acc$\uparrow$} & \mtSub{$H\!\uparrow$} & \mtSub{Min\,$H\!\uparrow$} & \mtSub{Viol.$\!\downarrow$}'
         +r' & & \mtMark{tbTeal}{Right} & \mtMark{tbRust}{Wrong} & \mtMark{tbReview}{Rev.} & & \\'),
        r'\midrule',
    ]
    for j,m in enumerate(methods):
        if j in groups_hdr:
            if j>0: lines.append(r'\addlinespace[2.0pt]\midrule[0.35pt]')
            lines.append(r'\multicolumn{15}{@{}l}{\fontsize{7.25}{8.4}\selectfont\textit{'+groups_hdr[j]+r'}} & & '+axis_top+r' \\[1.0pt]')
        rc_group = methods[3:]
        def fmt_cell(x, vals, fmt_str='{:.2f}', pick='max'):
            return bold_best(x, vals, fmt_str, pick) if j>=3 else fmt_str.format(x)
        label = 'Conf. Abstention' if m=='Conformal Abstention' else show(m)
        cells = [label]
        for t in task_order:
            cells.append(fmt_cell(num(val[t,m]['Acc']),[num(val[t,o]['Acc']) for o in rc_group]))
        cells.append('')
        cells.append(fmt_cell(num(val['Overall',m]['Acc']),[num(val['Overall',o]['Acc']) for o in rc_group]))
        cells.append(fmt_cell(scores[m],[scores[o] for o in rc_group]))
        cells.append(fmt_cell(min_h[m],[min_h[o] for o in rc_group]))
        cells.append(f'{violations[m]}/24'+(r'$^*$' if m=='CLEAR-Pro' and violations[m]==1 else ''))
        cells.append('')
        r_v,w_v,rv_v = rates[m]
        cells.append(fmt_cell(r_v,[rates[o][0] for o in rc_group],'{:.1f}','max'))
        cells.append(fmt_cell(w_v,[rates[o][1] for o in rc_group],'{:.1f}','min'))
        cells.append(fmt_cell(rv_v,[rates[o][2] for o in rc_group],'{:.1f}','min'))
        cells.append('')
        b1 = r_v/1000.0*bar_w; b2 = w_v/1000.0*bar_w; b3 = bar_w-b1-b2
        cells.append(r'\raisebox{0.55pt}{\mtBar'+f'{{{b1:.4f}}}{{{b2:.4f}}}{{{b3:.4f}}}'+'}')
        lines.append(row(cells))
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        r'\setlength{\abovecaptionskip}{3.5pt}',
        (r'\caption{\figtitle{Accuracy and workload.} Acc is the percentage of released answers that are correct. '
         r'$H$ averages the harmonic mean of review and token savings across task--setting pairs. '
         r'Min\,$H$ is the lowest task mean. Viol.\ counts pairs where a mean risk exceeds its limit '
         r'($^*$95\% CI includes the limit). Rev.\ counts human reviews, including audits.}'),
        r'\label{tab:main_dataset}',
        r'\endgroup',
        r'\end{table*}',
    ]
    destination.write_text('\n'.join(lines)+'\n',encoding='utf8')

def risk_table():
    out=[r"""\begin{table}[t]
\begingroup
\centering
\footnotesize
\setlength{\tabcolsep}{4.45pt}
\setlength{\aboverulesep}{0pt}
\setlength{\belowrulesep}{0pt}
\setlength{\extrarowheight}{1.4pt}
\renewcommand{\arraystretch}{1.03}
\begin{tabular}{@{}llrrrr@{}}
\toprule[0.9pt]
\textbf{Task} & \textbf{Method} & \textbf{$E$} & \textbf{$A$} & \textbf{$B$} & \textbf{Any} \\
 & & {\scriptsize ($\le 10$)} & {\scriptsize ($\le 3$)} & {\scriptsize ($\le 3$)} & {\scriptsize (exceed)} \\
\midrule[0.6pt]"""]
    for task in (*TASKS, 'Overall'):
        if task != 'FinQA':
            out.append(r'\midrule[0.6pt]' if task=='Overall' else r'\midrule[0.35pt]')
        for i, method in enumerate(METHODS):
            name = 'AG News' if task == 'AGNews' else task
            label = r'\multirow{3}{*}{'+name+'}' if i == 0 else ''
            fields = [show(method), *[fmt(num(val[task, method][k])) for k in ('E','A','B','Any')]]
            if task == 'Overall':
                label = r'\multirow{-3}{*}{\textbf{Overall}}' if i==2 else ''
                fields = [r'\textbf{'+v+'}' for v in fields]
            out.append(row([label, *fields]))
    out.append(r"""\bottomrule[0.9pt]
\end{tabular}
\caption{\figtitle{Empirical residual risks and single-audit exceedance rates (\%) for \plusmethod{} methods.}}
\label{tab:cert_checks}
\tabnote{Targets for $E$, $A$ and $B$ are $10\%$, $3\%$ and $3\%$. Any counts draws exceeding at least one limit. Each pair uses $500$ uniform audits. See Table~\ref{tab:app_loss_eq} for task-specific losses.}
\endgroup
\end{table}""")
    (T/'exp_risk.tex').write_text('\n'.join(out)+'\n', encoding='utf8')

def appendix():
    out=[r'''\begin{table*}[t]
\apptable
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrrrr@{}}
\toprule
Method & Acc & F1 & RS & TS & $E$ & $A$ & $B$ & Any & Calls & Pairs \\
\midrule''']
    extra=read('calls')
    for m in [*EXTRA[1:3],*methods, *EXTRA[3:], 'Local-first','Task masks only']:
        if m in ('1D-Vote','Worst-case loss','CLEAR','Equal risk split','Local-first'):out.append(r'\midrule')
        v=val['Overall',m]; calls=np.mean([np.mean([float(r['late_calls']) for r in extra if r['method']==m and r['setting']==s]) for s in ['P0','P1','P2','S1','S2']])
        out.append(row([show(m),*[fmt(num(v[k])) for k in ('Acc','F1','Rev','Tok','E','A','B','Any')],f'{calls:.1f}',v['quality_cells']]))
    out.append(r'''\bottomrule
\end{tabular*}
\caption{\figtitle{All routing outcomes.} Percentages use the same weighting as Table~\ref{tab:main_dataset}. Any counts draws exceeding a limit. Calls counts unaudited late calls per batch. Pairs counts task--setting pairs with releases, which enter Acc and F1. F1 uses macro F1 for classification, token overlap for HotpotQA and correctness for finance.}
\label{tab:all-outcomes}
\end{table*}''');(T/'exp_outcomes.tex').write_text('\n'.join(out)+'\n',encoding='utf8')
    p=T/'exp_contrasts.tex'
    out = [r"""\begin{table*}[t]
\apptable\scriptsize
\setlength{\extrarowheight}{0pt}
\renewcommand{\arraystretch}{1.02}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrr@{}}
\toprule
& & \multicolumn{2}{c}{\textbf{Review savings (pp)}} & \multicolumn{2}{c@{}}{\textbf{Token savings (pp)}} \\
\cmidrule(lr){3-4}\cmidrule(l){5-6}
\textbf{Method} & \textbf{Control} & $\Delta$RS & \textbf{95\% CI} & $\Delta$TS & \textbf{95\% CI} \\
\midrule"""]
    extra = PAPER.parents[1] / 'artifacts/supplement/extra_ablations.csv'
    with extra.open(encoding='utf8') as f:
        order_rows = list(csv.DictReader(f))
    pairs={(r['method'],r['control']):r for r in read('paired')}
    for i,(m,ctrls) in enumerate(GROUPS.items()):
        if i:out.append(r'\midrule')
        ctrls = list(ctrls)
        if m == 'CLEAR':
            ctrls.append('Random Pass-2 order')
            pairs[m, ctrls[-1]] = order_rows[0]
        if m == 'CLEAR-Pro':
            for key, z in zip(('Random', 'Cheapest'), order_rows[1:]):
                ctrls.append(key + r', $\tau{=}0.90$')
                pairs[m, ctrls[-1]] = z
        for j,k in enumerate((['Budget-transfer cascade'] if m in METHODS else [])+ctrls):
            r=pairs[m,k];c=[show(m) if j==0 else '',show(k)]
            for metric in ['Rev','Tok']:
                d,lo,hi=[float(r[a]) for a in ('d'+metric,metric+'_low',metric+'_high')]; prec=4 if 0<abs(d)<.01 else 2
                c.extend([f'${d:.{prec}f}$',f'$[{lo:.{prec}f},\\,{hi:.{prec}f}]$'])
            out.append(row(c))
    out.append(r'''\bottomrule
\end{tabular*}
\caption{\figtitle{Paired differences in savings.} Each row subtracts the control on paired draws. Pointwise intervals resample draws jointly. Task masks only recovers the original base rule.}
\label{tab:paired-results}
\end{table*}''');p.write_text('\n'.join(out)+'\n',encoding='utf8')

def table(name, columns, rows, caption, tag, small=False):
    text = [
        r'\begin{table}[!ht]', r'\apptable' + (r'\scriptsize' if small else ''),
        r'\setlength{\tabcolsep}{1.2pt}',
        r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l' + 'r'*(len(columns)-1) + '@{}}',
        r'\toprule',
    ]
    if name == 'settings':
        text.append(row([''] + [r'\multicolumn{2}{c}{'+show(m)+'}' for m in METHODS]))
        text.append(r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}')
    text.extend([row(columns), r'\midrule', *map(row, rows), r'\bottomrule', r'\end{tabular*}',
                 r'\caption{'+caption+'}', r'\label{tab:'+tag+'}', r'\end{table}'])
    (T / f'replay_{name}.tex').write_text('\n'.join(text)+'\n', encoding='utf8')


def f(r, *keys):
    return [fmt(num(r[k])).replace('-', '$-$') if r[k] != 'NA' else '--' for k in keys]

def render_tables():
    T.mkdir(parents=True, exist_ok=True)
    main_table()
    risk_table()
    appendix()
    calls=read('calls');prio=['Worst-case loss','Conformal Abstention',EXTRA[0],*METHODS];cost=[];us=[]
    for m in [*EXTRA[1:3],*prio]:
        vals=[np.mean([[float(r[k]) for k in ('USD','low','mid','high','late_calls')] for r in calls if r['method']==m and r['setting']==s],axis=0) for s in ['P0','P1','P2','S1','S2']]
        a=np.mean(vals,0);v=val['Overall',m];assert np.isclose(a[0],float(v['USD']))
        cost.append([show(m),*f(v,'Rev','Tok','USD'),f'{a[-1]:.1f}']);us.append([show(m),*map(fmt,a[:4])])
    table('audit',['Method','RS','TS',r'\$/1k','Calls'],cost,r'\figtitle{Common audit.} All methods pay for every audited route. Dollar estimates here cover late-model inference including auxiliary calls. Calls counts extra late calls per batch.','app_uniform_cost')
    table('pricing',['Method','Late','Low','Mid','High'],us,r'\figtitle{Illustrative inference cost per 1,000 questions (USD).} Low, Mid and High add the early-model rates described in the text.','local-cost-sensitivity')
    rows=[]
    settings = read('settings')
    for s in ['P0','S1','S2','P1','P2','P1+P2','Finance','HotpotQA','Classification']:
        rs = [r for r in settings if r['setting'] == s]
        rows.append([s, *[v for r in rs for v in f(r,'Rev','Tok')]])
    table('settings',['Setting','RS','TS','RS','TS','RS','TS'],rows,r'\figtitle{Gains over budget transfer (pp).} Successive RS/TS pairs report \plusmethod{}, \balmethod{} and \promethod{}. The bottom three rows group tasks.','by-setting',small=True)
