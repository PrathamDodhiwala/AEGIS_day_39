from pathlib import Path
import pandas as pd, numpy as np, json
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
R=Path(__file__).resolve().parents[1]; D=R/'reference'
def read(n): return pd.read_csv(D/(n+'.csv'))
def records(d): return json.loads(d.to_json(orient='records'))
t=read('transaction_dataset').merge(read('expected_risk_scores'),on='transaction_id',validate='one_to_one'); l=read('expected_fraud_losses'); cases=read('investigation_cases'); f=read('financial_features'); app=FastAPI(title='AEGIS')
@app.get('/api/summary')
def summary(): return records(read('expected_portfolio_metrics'))[0]
@app.get('/api/queue')
def queue(q:str='',limit:int=100):
 d=t[t.transaction_id.str.contains(q,case=False,regex=False)|t.account_id.str.contains(q,case=False,regex=False)]; return records(d.sort_values('risk_score',ascending=False).head(min(max(limit,1),500)))
@app.get('/api/case/{tid}')
def detail(tid:str):
 d=t[t.transaction_id==tid]
 if d.empty: raise HTTPException(404,'Unknown transaction')
 x=d.iloc[0]; h=t[(t.account_id==x.account_id)&(t.transaction_timestamp<=x.transaction_timestamp)].sort_values('transaction_timestamp').tail(30)
 return dict(transaction=records(d)[0],history=records(h),features=records(f[f.transaction_id==tid]),cases=records(cases[cases.transaction_id==tid]))
allowed=['monthly_fraud_summary','channel_summary','merchant_summary','expected_threshold_costs','expected_stress_results','expected_invoice_anomalies','investigation_cases','validation_cases']
@app.get('/api/table/{name}')
def table(name:str):
 if name not in allowed: raise HTTPException(404)
 return records(read(name).head(1000))
@app.get('/api/export/{name}')
def export(name:str):
 if name not in allowed: raise HTTPException(404)
 return FileResponse(D/(name+'.csv'),filename=name+'.csv')
@app.get('/api/models')
def models(): return json.loads((R/'model_results.json').read_text())
class Note(BaseModel):
 transaction_id:str
 note:str
@app.post('/api/note')
def note(n:Note):
 if n.transaction_id not in set(t.transaction_id) or not n.note.strip(): raise HTTPException(400)
 from datetime import datetime,timezone
 with (R/'review_log.jsonl').open('a',encoding='utf8') as out: out.write(json.dumps(dict(**n.model_dump(),timestamp=datetime.now(timezone.utc).isoformat()))+'\n')
 return {'saved':True}
app.mount('/',StaticFiles(directory=R/'frontend',html=True),name='frontend')
