"""Две модели прогноза стоимости фиксированной продуктовой корзины. Python3.10+, без зависимостей."""
from pathlib import Path
import math,json,csv,argparse,statistics

class RNG:
    def __init__(self,seed):self.x=seed&0xffffffff
    def uniform(self):
        self.x=(1664525*self.x+1013904223)&0xffffffff
        return (self.x+0.5)/4294967296
    def normal(self):return math.sqrt(-2*math.log(self.uniform()))*math.cos(2*math.pi*self.uniform())

def fit_linear(rows):
    n=len(rows);t=[r['year']-rows[0]['year'] for r in rows];y=[r['cost'] for r in rows]
    sums=dict(n=n,t=sum(t),y=sum(y),t2=sum(x*x for x in t),ty=sum(a*b for a,b in zip(t,y)))
    b=(n*sums['ty']-sums['t']*sums['y'])/(n*sums['t2']-sums['t']**2);a=statistics.mean(y)-b*statistics.mean(t)
    return dict(a=a,b=b,first_year=rows[0]['year'],sums=sums)

def fit_stochastic(rows):
    logs=[math.log(b['cost']/a['cost']) for a,b in zip(rows,rows[1:])]
    return dict(logs=logs,mu=statistics.mean(logs),sigma=statistics.stdev(logs),last=rows[-1]['cost'],last_year=rows[-1]['year'],sumlogs=sum(logs),sumlogs2=sum(x*x for x in logs))

def quantile(xs,p):
    s=sorted(xs);at=(len(s)-1)*p;i=int(at);return s[i]+(s[min(i+1,len(s)-1)]-s[i])*(at-i)

def simulate(fit,years,seed=241327,n=10000):
    rng=RNG(seed);matrix=[];examples=[]
    for r in range(n):
        x=fit['last'];trajectory=[];steps=[]
        for year in years:
            z=rng.normal();old=x;x*=math.exp(fit['mu']+fit['sigma']*z);trajectory.append(x)
            if r<3:steps.append(dict(year=year,z=z,start=old,end=x))
        matrix.append(trajectory)
        if r<3:examples.append(steps)
    summary=[]
    for j,year in enumerate(years):
        values=[x[j] for x in matrix];mean=statistics.mean(values);se=statistics.stdev(values)/math.sqrt(n)
        h=year-fit['last_year'];analytic=fit['last']*math.exp(h*(fit['mu']+fit['sigma']**2/2))
        summary.append(dict(year=year,mean=mean,analytic=analytic,median=quantile(values,.5),p05=quantile(values,.05),p95=quantile(values,.95),se=se,mc95=[mean-1.96*se,mean+1.96*se]))
    return dict(summary=summary,examples=examples,matrix=matrix)

def evaluate(rows,n=10000):
    checks=[]
    for i in range(3,len(rows)):
        train=rows[:i];actual=rows[i];lin=fit_linear(train);st=fit_stochastic(train)
        pred1=lin['a']+lin['b']*(actual['year']-lin['first_year'])
        sim=simulate(st,[actual['year']],241327+actual['year'],n)['summary'][0]
        checks.append(dict(year=actual['year'],train_end=train[-1]['year'],actual=actual['cost'],math=pred1,simulation=sim['mean'],simulation_analytic=sim['analytic'],simulation_se=sim['se'],naive=train[-1]['cost']))
    metrics={}
    for key in ['math','simulation','naive']:
        errors=[x[key]-x['actual'] for x in checks]
        metrics[key]=dict(mae=statistics.mean(abs(x) for x in errors),rmse=math.sqrt(statistics.mean(x*x for x in errors)),mape=statistics.mean(abs(x[key]-x['actual'])/x['actual'] for x in checks)*100)
    winner=min(['math','simulation'],key=lambda x:metrics[x]['rmse'])
    linear=fit_linear(rows);stoch=fit_stochastic(rows);future=simulate(stoch,list(range(2026,2031)),241327,n)
    forecast=[]
    for s in future['summary']:
        m=linear['a']+linear['b']*(s['year']-linear['first_year'])
        forecast.append(dict(**s,math=m,chosen=m if winner=='math' else s['mean']))
    return dict(history=rows,validation=checks,metrics=metrics,winner=winner,linear=linear,stochastic=stoch,forecast=forecast,simulation=future,n=n,seed=241327,target='Стоимость фиксированной недельной корзины, руб.',source='https://rosstat.gov.ru/storage/mediabank/sred_potreb_cen_1991-2025.xlsx')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,default=Path(__file__).parent/'data/input.json');parser.add_argument('--output',type=Path,default=Path(__file__).parent/'results');args=parser.parse_args()
    data=json.loads(args.input.read_text(encoding='utf-8'))
    if data.get('products'):
        years=[x['year'] for x in data['history']]
        data['history']=[dict(year=y,cost=sum(p['quantity']*p['prices'][j] for p in data['products'])) for j,y in enumerate(years)]
    if any(x['cost']<=0 for x in data['history']):raise ValueError('Стоимость корзины должна быть положительной')
    result=evaluate(data['history']);args.output.mkdir(exist_ok=True,parents=True)
    (args.output/'results.json').write_text(json.dumps({k:v for k,v in result.items() if k!='simulation'}|{'simulation_examples':result['simulation']['examples']},ensure_ascii=False,indent=2),encoding='utf-8')
    with (args.output/'trajectories.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';');writer.writerow(['Траектория',2026,2027,2028,2029,2030]);writer.writerows([i+1,*row] for i,row in enumerate(result['simulation']['matrix']))
    print(json.dumps(result['metrics'],ensure_ascii=False,indent=2));print('Лучшая из двух моделей:',result['winner'])

if __name__=='__main__':main()
