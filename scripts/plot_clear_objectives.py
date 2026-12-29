"""Separate changes to the replay inputs from changes to routing."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]/'results'
out = root/'clear_objectives'


def load(path):
    with path.open(encoding='utf-8-sig') as f:
        return {r['method']: (float(r['saved']), float(r['tok'])) for r in csv.DictReader(f)
                if r['scope']=='All' and r.get('protocol','original')=='original'}


old = load(root/'clear_cost/eval/summary.csv')
cur = load(out/'eval/summary.csv')
strict = load(out/'bound/eval/original/summary.csv')
rows = [
    ('上一轮 Balance',cur['Balance-v1'],old['Balance']),
    ('上一轮 Pro',cur['Pro-v1'],old['Pro']),
    ('Balance',cur['Balance'],cur['Balance-v1']),
    ('预测版 Pro',cur['Pro'],cur['Pro-v1']),
    ('预测版 Pro',cur['Pro'],cur['Balance']),
    ('保底版 Pro-90',strict['Pro-90'],cur['Balance'])]
groups = ['只换新版解析','只换决策公式','与新 Balance 相比']
ink, grey, teal, rust = '#142f45','#53687a','#007566','#b24628'
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'text.color':ink,
                     'xtick.color':grey,'axes.unicode_minus':False})
fig,axes = plt.subplots(1,2,figsize=(10.2,6.2))
fig.subplots_adjust(left=.27,right=.97,top=.79,bottom=.154,wspace=.12)
fig.text(.035,.916,'CLEAR   |   解析更新与算法改动分别带来多少变化',size=18,weight='bold')
fig.text(.036,.855,'沿用原参考答案。两列均为差值，单位为百分点。正值表示多放行或多节省。',color=grey)
ys = [7,6,4.25,3.25,1.5,.5]
for col,ax in enumerate(axes):
    ax.set_title(['自动放行率变化','后段主调用 Token 节省率变化'][col],weight='bold',pad=11,color=ink)
    ax.set_xlim([(-6.9,2.2),(-8.8,23.5)][col])
    ax.set_xticks([[-6,-4,-2,0,2],[-5,0,5,10,15,20]][col])
    ax.set_ylim(-.15,7.98)
    ax.set_yticks([])
    ax.tick_params(length=0,pad=6,labelsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis='x',lw=.7,color='#dfe8ee',zorder=0)
    ax.set_axisbelow(True)
    ax.axvline(0,color='#71879a',lw=1)
    for y in (5.43,2.68):
        ax.axhline(y,color='#d7e2e9',lw=.9)
    for y,(name,a,b) in zip(ys,rows):
        v = a[col]-b[col]
        color = teal if v>0 else rust
        ax.barh(y,v,height=.46,facecolor=color+'38',edgecolor=color,lw=1.35)
        ax.annotate(f'{v:+.2f}',(v,y),xytext=(5 if v>0 else -5,0),textcoords='offset points',
                    ha='left' if v>0 else 'right',va='center',color=color,weight='bold')
        if col==0:
            ax.text(-.07,y,name,transform=ax.get_yaxis_transform(),ha='right',va='center')
    if col==0:
        for y,title in zip(ys[::2],groups):
            ax.text(-.705,y+.66,title,transform=ax.get_yaxis_transform(),weight='bold',va='center',size=11)
fig.text(.035,.035,'5 种设置，24 个任务与设置组合，每组 500 轮。第二组比较各自上一轮算法与本轮算法，均用新版解析。',size=10,color=grey)
fig.savefig(out/'objective_effects_v1.png',dpi=160,facecolor='white')
