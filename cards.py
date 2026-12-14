import os, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
src=open("../challenger-oring-logistic/cards.py",encoding="utf-8").read().split("d=pd.read_csv")[0]
src=src.replace("os.chdir(os.path.dirname(os.path.abspath(__file__))); ","").replace('SRC="Data: space shuttle O-ring records (Dalal, Fowlkes and Hoadley, 1989), via Rdatasets vcd::SpaceShuttle"','SRC="Data: Prussian army horse-kick deaths, 1875-1894 (Bortkiewicz, 1898), via Rdatasets vcd::VonBort"')
exec(src)
from scipy.stats import poisson
d=pd.read_csv("data/vonbort.csv"); y=d[d.fisher=="yes"].deaths.to_numpy(); lam=y.mean()
obs=[(y==k).sum() for k in range(4)]+[(y>=4).sum()]; exp=200*np.r_[poisson.pmf(np.arange(4),lam),poisson.sf(3,lam)]
by=d.groupby("year").deaths.sum()
f=card(1,"Soldiers killed by horse kicks:\nis it just chance?","The classic 1898 example of the Poisson distribution, refitted on the full table.")
for x,big,small in [(65,"14","Prussian army corps,\nfollowed for 20 years"),(415,"196","deaths from horse\nkicks, 1875 to 1894"),(745,"3 to 18","deaths per year\nacross all corps")]:
    T(f,x,330,big,34,OR,"bold"); T(f,x,420,small,16,INK)
a=axes(f,[0.1,0.14,0.82,0.36]); a.bar(by.index,by.values,color=NAVY); a.set_ylabel("deaths per year",fontsize=14)
save(f,"card1_question")
f=card(2,"Method and equations","Poisson counts, a dispersion check, and a regression with corps and year.")
def H(y_,s): T(f,65,y_,s,19.5,OR,"bold")
H(265,"Count of deaths in one corps in one year")
T(f,65,350,r"$P(Y=k)=\frac{e^{-\lambda}\lambda^{k}}{k!},\quad\hat\lambda=\bar y,\quad E[Y]=\mathrm{Var}(Y)=\lambda$",24)
H(460,"Dispersion index: D/(n-1) is near 1 if Poisson")
T(f,65,550,r"$D=\sum_i (y_i-\bar y)^2/\bar y,\qquad D/(n-1)\approx 1$",25)
H(660,"Poisson regression")
T(f,65,735,r"$\log\lambda_{ct}=\mu+\alpha_c+\gamma_t$",27)
T(f,65,865,"Corps and year effects are tested by likelihood ratio, and the\ndispersion p-value is checked with 20,000 simulated samples.",17)
save(f,"card2_equations")
f=card(3,"On the classic 10 corps the\nfit is almost exact","Observed corps-years against Poisson expectation with 0.61 deaths per corps-year.")
x=np.arange(5); a=axes(f,[0.1,0.17,0.84,0.57]); a.bar(x-.2,obs,.4,color=NAVY,label="observed"); a.bar(x+.2,exp,.4,color=OR,label="Poisson")
for i in range(5):
    a.text(i-.2,obs[i]+1,str(obs[i]),ha="center",fontsize=13); a.text(i+.2,exp[i]+1,f"{exp[i]:.1f}",ha="center",fontsize=13,color=OR)
a.set_xticks(x); a.set_xticklabels(["0","1","2","3","4+"]); a.set_xlabel("deaths in one corps-year",fontsize=14); a.set_ylabel("corps-years (of 200)",fontsize=14); a.legend(frameon=False,fontsize=14)
T(f,65,965,"Mean 0.610, variance 0.611.",18)
save(f,"card3_chart")
f=card(4,"Results","The textbook subset looks purely random. The full table does not.")
for i,(lab,v) in enumerate([("Dispersion D/(n-1), 10 corps","1.00 (p = 0.47)"),("Dispersion D/(n-1), all 14 corps","1.09 (p = 0.15)"),("Corps effect, likelihood ratio","p = 0.016"),("Year effect, likelihood ratio","p = 0.005"),("Deaths per year by corps","0.35 to 1.25"),("Total deaths, 1875 vs 1880","3 vs 18")]):
    T(f,65,280+58*i,lab,18.5); T(f,1015,280+58*i,v,19.5,NAVY,"bold","right")
T(f,65,665,"An overall dispersion check can pass while real differences\nbetween groups and years are still there.",17.5,OR,"bold")
T(f,65,800,"Limits: small counts, and the regression does not say why some\nyears or corps were worse.",16,GREY)
T(f,65,920,"github.com/Dionlucil/horsekick-poisson",24,NAVY,"bold")
save(f,"card4_results")
