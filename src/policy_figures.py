"""Publication figures derived only from archived test-period tables."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def render(out):
    figures = out/'figures'
    figures.mkdir(exist_ok=True)
    summary = pd.read_csv(out/'summary.csv')
    selected = summary.query("response == 'standard' and allowance == 0.02 and forecast in ['weather','no_weather']")
    labels = ['TOU', 'Pass-through', 'Cost only', 'Peak-aware']
    keys = ['tou','wholesale','no_peak','optimized']
    colors = {'weather':'#00786D','no_weather':'#CF7736'}
    fig, axes = plt.subplots(2,1, figsize=(6.0,4.6), sharex=True, layout='constrained')
    for forecast, shift, name in [('no_weather',-.18,'Without weather'),('weather',.18,'With weather')]:
        frame = selected[selected.forecast == forecast].set_index('policy')
        for ax, col, label in zip(axes,['cost_usd','average_daily_peak_kw'],
                                  ['Test procurement cost difference (USD)','Mean daily peak difference (kW)']):
            y = frame.loc[keys,col] - frame.at['flat',col]
            ax.bar(np.arange(4)+shift,y,width=.32,color=colors[forecast],label=name)
            ax.axhline(0,color='#45585A',linewidth=.6)
            ax.set_ylabel(label,fontsize=8)
            ax.spines[['top','right']].set_visible(False)
            ax.grid(axis='y',linestyle=':',alpha=.28)
    axes[0].legend(frameon=False,ncols=2,fontsize=8)
    axes[1].set_xticks(np.arange(4), labels, fontsize=9)
    fig.suptitle('Policy effects relative to flat pricing', weight='semibold',fontsize=12)
    fig.savefig(figures/'policy_outcomes.png',dpi=190)
    plt.close(fig)

    bills=pd.read_parquet(out/'household_monthly.parquet').query(
        "forecast == 'weather' and policy == 'optimized' and response == 'standard' and allowance == 0.02")
    fig, ax=plt.subplots(figsize=(5.5,2.6),layout='constrained')
    for name, values, color in [('Before rebate',100*(bills.gross_usd/bills.reference_usd-1),'#CF7736'),
                                ('After 2% cap',bills.bill_change_pct,'#00786D')]:
        vals=np.sort(values)
        ax.step(vals,100*np.arange(1,len(vals)+1)/len(vals),where='post',color=color,label=name,linewidth=1.5)
    ax.axvline(2,color='#737373',lw=.8,ls=':')
    ax.set(xlabel='Monthly energy bill change from flat reference (%)',ylabel='Household-months at\nor below change (%)',ylim=(0,102))
    ax.grid(axis='y',linestyle=':',alpha=.28)
    ax.legend(frameon=False,fontsize=8,loc='lower right')
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(figures/'bill_protection.png',dpi=190)
    plt.close(fig)
