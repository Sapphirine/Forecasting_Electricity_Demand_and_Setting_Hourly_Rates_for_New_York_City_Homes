"""Build the scientific figures and LaTeX data macros used by the report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from study_results import ROOT, O, Study, TARIFFS

INK, TEAL, CORAL, GREY = "#17353d", "#09776c", "#b45730", "#63767a"
FIG = ROOT / "report/figures"


def finish(fig, name):
    fig.savefig(FIG / (name + ".png"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def tex_value(value, currency=False):
    """Preserve the reported precision and typeset the sign before the currency."""
    text = str(value)
    if text.startswith(("+", "-")):
        sign, digits = text[0], text[1:]
        if float(digits.replace(",", "")) == 0:
            sign = ""
        prefix = r"\numminus{}" if sign == "-" else sign
        return prefix + (r"\$" if currency else "") + digits
    return text


def summaries(study):
    y,n=study.w,study.n
    peak=study.ci.loc["optimized","peak_kw"]
    cost=study.ci.loc["optimized","cost_usd"]
    b=study.bills()
    keys = dict(
        wm=f"{study.mw.mae:.2f}",nm=f"{study.mn.mae:.2f}",gain=f"{study.improvement:.1f}",
        saving=f"{study.saving:,.2f}",costpct=f"{100*study.saving/n.cost_usd:.2f}",
        primarycost=f"{y.cost_usd:,.2f}",othercost=f"{n.cost_usd:,.2f}",
        margin=f"{abs(y.margin_usd):,.2f}",deltaMargin=f"{y.margin_usd-n.margin_usd:,.2f}",
        flatgap=f"{study.flatgap:,.2f}",retaildiff=f"{study.saving-study.flatgap:+.2f}",
        maxpeak=f"{y.peak_kw:.2f}",origpeak=f"{study.summary('weather','flat').peak_kw:.2f}",
        dailyPeak=f"{peak.mean_weather_minus_no_weather:+.3f}",peakLo=f"{peak.lower_95:+.3f}",peakHi=f"{peak.upper_95:+.3f}",
        dailyCost=f"{cost.mean_weather_minus_no_weather:+.3f}",costLo=f"{cost.lower_95:+.3f}",costHi=f"{cost.upper_95:+.3f}",
        shifted=f"{y.shifted_kwh:,.1f}",shiftpct=f"{100*y.shifted_kwh/y.energy_kwh:.3f}",
        fallbacks=int(y.fallback_days),shortfalls=int(y.shortfall_months),recipients=int(y.unique_recipients),
        rebate=f"{y.rebate_usd:.2f}",strictRebate=f"{study.summary(allowance=0).rebate_usd:.2f}",
        looseRebate=f"{study.summary(allowance=.05).rebate_usd:.2f}",
        climMAE=f"{study.config['test_weather_mae_c']:.2f}",
        zoneWeather=f"{study.metric('weather',target='zone_load_mw').mae:.1f}",
        zoneHist=f"{study.metric('no_weather',target='zone_load_mw').mae:.1f}",
        warm=f"{study.metric('warm_bias').mae:.2f}",oracle=f"{study.metric('perfect').mae:.2f}",
        lowBills=f"{b.loc[b.group.eq('Lower flex'),'bill_change_pct'].mean():+.2f}",
        highBills=f"{b.loc[b.group.eq('Higher flex'),'bill_change_pct'].mean():+.2f}",
        billMedian=f"{b.bill_change_pct.median():+.2f}",billUpper=f"{b.bill_change_pct.quantile(.95):+.2f}",
        billMax=f"{b.bill_change_pct.max():+.2f}",
    )
    boot=study.config["paired_portfolio_mae_kwh"]
    keys.update(deltaMae=f"{boot['daily_mean_weather_minus_no_weather']:+.2f}", maeLo=f"{boot['ci95'][0]:+.2f}",maeHi=f"{boot['ci95'][1]:+.2f}")
    july=pd.read_csv(O/"forecast/monthly_metrics.csv").query("month==7").set_index("inputs")
    keys.update(julyW=f"{july.at['weather','mae']:.2f}",julyN=f"{july.at['no_weather','mae']:.2f}")
    tex="".join(r"\newcommand{\res"+k+"}{"+tex_value(v, currency=(k=="dailyCost"))+"}\n" for k,v in keys.items())
    def rows(cmd, rows):
        slash = chr(92)
        return slash+"newcommand{"+slash+cmd+"}{\n"+(" "+slash*2+"\n").join(" & ".join(map(tex_value,row)) for row in rows)+"\n}\n"
    rows_forecast=[]
    for family, arm, desc in [("weekly_naive","no_weather","Weekly persistence"),("ridge","no_weather","Ridge / history"),("ridge","weather","Ridge / weather"),("boosted_trees","no_weather","Trees / history"),("boosted_trees","weather","Trees / weather")]:
        m=study.metric(arm,family)
        rows_forecast.append([desc,f"{m.mae:.2f}",f"{m.rmse:.2f}",f"{m.actual_peak_hour_mae:.2f}"])
    tex+=rows("forecastrows",rows_forecast)
    rows_policy=[]
    for code in ["flat","tou","wholesale","no_peak","optimized"]:
        r=study.summary(policy=code)
        rows_policy.append([TARIFFS[code],f"{r.cost_usd:,.2f}",f"{r.average_daily_peak_kw:.2f}",f"{r.rebate_usd:.2f}",f"{r.margin_usd:,.2f}"])
    tex+=rows("policyrows",rows_policy)
    rows_regime=[]
    for c in ["cold","mild","hot"]:
        w=study.regime.loc[("weather","optimized","standard",c)]
        n=study.regime.loc[("no_weather","optimized","standard",c)]
        rows_regime.append([c.capitalize(),int(w.days),f"{w.mean_daily_cost_usd-n.mean_daily_cost_usd:+.2f}",f"{w.mean_daily_peak_kw-n.mean_daily_peak_kw:+.3f}",f"{w.mean_daily_shift_kwh:.2f}"])
    tex+=rows("regimerows",rows_regime)
    rows_sens=[]
    for c,desc in {"standard":"Standard","zero":"Zero response","lower_participation":"Low participation","lower_flexibility":"Less eligible energy","narrow_window":"One-hour window","high_inconvenience":"Higher inconvenience","rebate_aware":"Rebate-aware"}.items():
        r=study.summary(response=c)
        rows_sens.append([desc,f"{r.shifted_kwh:.1f}",f"{r.average_daily_peak_kw:.2f}",f"{r.margin_usd:,.1f}"])
    tex+=rows("sensitivityrows",rows_sens)
    (ROOT/"report/results.tex").write_text(tex)


def figures(s):
    plt.rcParams.update({"font.size":10,"axes.labelcolor":INK,"text.color":INK,"xtick.color":GREY,"ytick.color":GREY,"axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,"axes.spines.bottom":False})
    f,ax=plt.subplots(figsize=(6.7,2.9),layout="constrained")
    b=s.bills()
    colors=[TEAL,CORAL]
    for (name,frame),color in zip(b.groupby("group"),colors):
        values=np.sort(frame.bill_change_pct);p=(np.arange(len(values))+1)/len(values)
        ax.step(values,p*100,where="post",color=color,lw=2,label=f"{name} ({frame.household_id.nunique()} homes)")
    ax.grid(axis="y",color="#dee6e4");ax.axvline(0,color=GREY,lw=1,ls=":");ax.axvline(2,color=GREY,lw=1,ls="--");ax.set_xlabel("Monthly net bill change from flat reference (%)");ax.set_ylabel("Household-months (%)");ax.legend(frameon=False,loc="upper left",fontsize=9);finish(f,"bill_distribution")


if __name__=="__main__":
    s=Study()
    FIG.mkdir(parents=True,exist_ok=True)
    summaries(s)
    figures(s)
