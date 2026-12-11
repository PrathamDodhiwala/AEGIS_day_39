from pathlib import Path
import csv, math, random, collections, datetime as dt, statistics as st, json
P=Path(__file__).parent
R=random.Random(39026)
def save(name, rows):
    rows=list(rows)
    with (P/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return rows
def rnd(x):return round(x,2)
accounts=[dict(account_id=f'A{i:05}',customer_id=f'C{i:05}',opening_balance_inr=100000,account_age_days=R.randint(30,4000)) for i in range(2000)]
merchants=[dict(merchant_id=f'M{i:04}',merchant_category=['Retail','Travel','Utilities','Services','Food'][i%5]) for i in range(250)]
save('account_master',accounts);save('merchant_master',merchants)
bal=[100000.]*2000;hist=[[] for _ in accounts]; trans=[];features=[];labels=[];scores=[];losses=[];recoveries=[];cases=[];latent=[R.random() for _ in accounts]
start=dt.datetime(2025,4,1); end=dt.datetime(2026,3,31,23,59); cutoff=dt.datetime(2026,6,30)
for i in range(50000):
    t=start+(end-start)*i/49999; a=R.randrange(2000); m=R.randrange(250); h=hist[a]; prev=bal[a]; typ='Credit' if R.random()<.32 else 'Debit'; amount=rnd(min(max(100,R.lognormvariate(8.0,1.05)),max(prev,1)) if typ=='Debit' else R.lognormvariate(9.1,.8)); amount=min(amount,prev) if typ=='Debit' else amount
    if amount<=0: typ='Credit';amount=10000
    bal[a]=rnd(prev+amount*(1 if typ=='Credit' else -1)); channel=R.choice(['UPI','Card','Bank transfer','Wallet']); newdev=int(R.random()<.08); newben=int(not any(x[3]==m for x in h)); failed=int(R.random()<.025); refund=int(typ=='Credit' and R.random()<.15); mean=st.mean(x[1] for x in h) if h else None; sd=st.pstdev(x[1] for x in h) if h else None; last24=[x for x in h if (t-x[0]).total_seconds()<=86400]; last1=[x for x in last24 if (t-x[0]).total_seconds()<=3600]; ratio=amount/mean if mean else None; z=(amount-mean)/sd if sd else None; merchant_n=sum(x[3]==m for x in h); channel_n=sum(x[4]==channel for x in h); dup=int(any(x[1]==amount and x[3]==m for x in last24)); tid=f'T{i+1:06}'
    trans.append(dict(transaction_id=tid,account_id=accounts[a]['account_id'],customer_id=accounts[a]['customer_id'],merchant_id=merchants[m]['merchant_id'],transaction_timestamp=t.isoformat(),transaction_amount=amount,transaction_currency='INR',transaction_type=typ,payment_channel=channel,merchant_category=merchants[m]['merchant_category'],account_balance_before=prev,account_balance_after=bal[a],account_age=accounts[a]['account_age_days']+(t-start).days,historical_transaction_frequency=len(h),historical_average_transaction_amount=mean,transaction_count_previous_hour=len(last1),transaction_count_previous_24_hours=len(last24),transaction_value_previous_24_hours=rnd(sum(x[1] for x in last24)),new_device_indicator=newdev,new_beneficiary_indicator=newben,authentication_result='Step-up verified' if failed else 'Verified',previous_failed_transaction_count=sum(x[5] for x in h),historical_merchant_relationship=merchant_n,refund_indicator=refund))
    f=dict(transaction_id=tid,amount_deviation=amount-mean if mean else None,historical_average=mean,rolling_frequency=len(last24),rolling_value=rnd(sum(x[1] for x in last24)),velocity_per_hour=len(last1),balance_utilisation=amount/prev if prev and typ=='Debit' else None,amount_ratio=ratio,merchant_concentration=merchant_n/len(h) if h else None,channel_concentration=channel_n/len(h) if h else None,beneficiary_relationship=merchant_n,frequency_deviation=len(last24)-len(h)/max(1,(t-h[0][0]).total_seconds()/86400) if h else None,rolling_std=sd,amount_zscore=z,customer_spending_deviation=amount-mean if mean else None,failed_ratio=sum(x[5] for x in h)/len(h) if h else None,refund_ratio=sum(x[6] for x in h)/len(h) if h else None,duplicate_indicator=dup,amount_percentile=sum(x[1]<=amount for x in h)/len(h) if h else None,historical_fraud_exposure=None)
    features.append(f)
    # Toy educational score, deliberately not a production security rule.
    components=[min(1,(ratio or 0)/5),min(1,len(last1)/4),min(1,abs(z or 0)/5),failed,newdev,newben,min(1,f['failed_ratio'] or 0),min(1,amount/100000)]
    weights=[15,10,15,15,10,10,10,15];score=round(sum(x*y for x,y in zip(components,weights)),6);grade='Low' if score<25 else 'Moderate' if score<50 else 'High' if score<75 else 'Critical review';scores.append(dict(transaction_id=tid,risk_score=score,risk_grade=grade,reason='Behavioural review; not evidence of fraud'))
    # Latent random outcome, not a deterministic score threshold.
    prob=min(.25,.004+.018*latent[a]+.014*newdev+.008*newben+.02*failed+.005*math.log1p(amount/10000)); fraud=int(typ=='Debit' and R.random()<prob); confirm=t+dt.timedelta(days=R.randint(1,60)) if fraud else None; gross=rnd(amount*R.uniform(.5,1)) if fraud else 0; rec=rnd(gross*R.betavariate(2,4)) if fraud else 0; rexp=rnd(rec*.04); net=rnd(gross-rec+rexp); labels.append(dict(transaction_id=tid,fraud_outcome=fraud,fraud_confirmation_date=confirm.isoformat() if confirm else '',label_mature_date=(t+dt.timedelta(days=60)).isoformat(),gross_fraud_loss=gross,recovered_amount=rec,recovery_expenses=rexp,net_fraud_loss=net,customer_reimbursement=gross)); losses.append(dict(transaction_id=tid,gross_fraud_loss=gross,recovered_amount=rec,recovery_expenses=rexp,net_fraud_loss=net));
    if fraud:recoveries.append(dict(transaction_id=tid,recovery_date=(confirm+dt.timedelta(days=20)).isoformat(),recovered_amount=rec,recovery_expenses=rexp))
    h.append((t,amount,typ,m,channel,failed,refund))
for name,rows in [('transaction_dataset',trans),('financial_features',features),('fraud_outcome_labels',labels),('expected_risk_scores',scores),('expected_fraud_losses',losses),('recovery_records',recoveries)]:save(name,rows)
for j,s in enumerate(sorted(range(len(scores)),key=lambda i:scores[i]['risk_score'],reverse=True)[:600]):
    tr=trans[s];l=labels[s];t=dt.datetime.fromisoformat(tr['transaction_timestamp']); closed=j%10!=0; complete=max(t+dt.timedelta(days=3),dt.datetime.fromisoformat(l['fraud_confirmation_date']) if l['fraud_outcome'] else t+dt.timedelta(days=3));cases.append(dict(investigation_id=f'I{j+1:04}',transaction_id=tr['transaction_id'],alert_timestamp=t.isoformat(),alert_reason='Synthetic prioritisation',risk_score=scores[s]['risk_score'],estimated_exposure=tr['transaction_amount'],assigned_investigator=f'Analyst {j%8+1}',investigation_status='Closed' if closed else 'Open',investigation_start_time=t.isoformat(),investigation_completion_time=complete.isoformat() if closed else '',confirmed_outcome=('Confirmed fraud' if l['fraud_outcome'] else 'Legitimate') if closed else 'Unresolved',investigation_cost=750,gross_loss=l['gross_fraud_loss'] if closed else None,recovered_amount=l['recovered_amount'] if closed else None,net_loss=l['net_fraud_loss'] if closed else None,resolution_time=(complete-t).total_seconds()/3600 if closed else None,reviewer_rationale='Simulated outcome, not real evidence' if closed else 'Pending review'))
save('investigation_cases',cases)
def summary(idx):
    ix=list(idx); n=len(ix);v=sum(trans[i]['transaction_amount'] for i in ix);f=sum(labels[i]['fraud_outcome'] for i in ix);g=sum(losses[i]['gross_fraud_loss'] for i in ix);r=sum(losses[i]['recovered_amount'] for i in ix);e=sum(losses[i]['recovery_expenses'] for i in ix);net=sum(losses[i]['net_fraud_loss'] for i in ix); return dict(transaction_count=n,transaction_value=rnd(v),confirmed_fraud_count=f,confirmed_fraud_value=rnd(sum(trans[i]['transaction_amount']*labels[i]['fraud_outcome'] for i in ix)),gross_loss=rnd(g),recovered=rnd(r),recovery_expenses=rnd(e),net_loss=rnd(net),fraud_incidence=f/n if n else None,loss_rate=net/v if v else None,recovery_rate=r/g if g else None)
metrics=summary(range(len(trans)));metrics.update(investigation_cost=450000,closed_cases=540,confirmed_alerts=sum(c['confirmed_outcome']=='Confirmed fraud' for c in cases),mean_resolution_hours=st.mean(c['resolution_time'] for c in cases if c['resolution_time'] is not None));metrics['alert_conversion']=metrics['confirmed_alerts']/540
save('expected_portfolio_metrics',[metrics]);
for key,name in [('transaction_timestamp','monthly_fraud_summary'),('payment_channel','channel_summary'),('merchant_category','merchant_summary'),('transaction_type','type_summary')]:
    groups=collections.defaultdict(list)
    for i,tr in enumerate(trans):groups[tr[key][:7] if key=='transaction_timestamp' else tr[key]].append(i)
    save(name,[dict(group=k,**summary(v)) for k,v in sorted(groups.items())])
save('fraud_risk_parameters',[dict(component=n,weight=w) for n,w in zip(['amount','velocity','behaviour','authentication','device','beneficiary','historical','exposure'],weights)])
save('fraud_risk_grade_mapping',[dict(grade=g,lower=l,upper=u) for g,l,u in [('Low',0,25),('Moderate',25,50),('High',50,75),('Critical review',75,101)]])
# Hypothetical cost scenarios, no model evaluation claim.
base=dict(volume=50000,prevalence=.015,severity=10000,recovery_rate=.3,investigation_cost=750,capacity=1000,fpr=.01,recall=.65,effectiveness=.6,friction=100)
scenarios=[('Base',{}),('Volume +25%',{'volume':62500}),('Prevalence double',{'prevalence':.03}),('Severity +50%',{'severity':15000}),('Reduced recovery',{'recovery_rate':.1}),('Cost increase',{'investigation_cost':1000}),('Capacity reduction',{'capacity':500}),('False positives increase',{'fpr':.03}),('Detection decline',{'recall':.35}),('Combined adverse',{'volume':62500,'prevalence':.03,'severity':15000,'recovery_rate':.1,'investigation_cost':1000,'capacity':500,'fpr':.03,'recall':.35})]
def economics(a):
    n=a['volume'];p=a['prevalence'];tp=n*p*a['recall'];fp=n*(1-p)*a['fpr']; alerts=tp+fp; served=min(alerts,a['capacity']); fraction=served/alerts if alerts else 0; prevented=tp*fraction*a['effectiveness']*a['severity']; gross=n*p*a['severity']-prevented;rec=gross*a['recovery_rate'];net=gross-rec;cost=served*a['investigation_cost'];fr=fp*fraction*a['friction'];return dict(expected_exposure=n*p*a['severity'],gross_loss=gross,recovered=rec,net_loss=net,investigation_cost=cost,friction_cost=fr,backlog=alerts-served,total_expected_cost=net+cost+fr,alerts=alerts,served=served,assumed_prevented_loss=prevented)
sa=[dict(scenario=n,**(base|a)) for n,a in scenarios];save('stress_scenario_assumptions',sa);sr=save('expected_stress_results',[dict(scenario=a['scenario'],**economics(a)) for a in sa]);ta=[dict(policy=n,**(base|a)) for n,a in [('Conservative',{'recall':.3,'fpr':.003}),('Balanced',{}),('Broad',{'recall':.85,'fpr':.05})]];save('threshold_cost_assumptions',ta);tc=save('expected_threshold_costs',[dict(policy=a['policy'],**economics(a)) for a in ta])
# Corporate baseline: exact Day 33 cash expense categories, excluding depreciation.
source=P.parent/'Day_33_MARGIN'/'product_sales.csv'; sums=collections.defaultdict(float)
with source.open() as f:
    for row in csv.DictReader(f):
        for k in ['direct_material_lakh','direct_labour_lakh','variable_mfg_overhead_lakh','fixed_mfg_overhead_lakh','packaging_lakh','distribution_lakh','commission_lakh','admin_lakh','marketing_lakh','other_opex_lakh']:sums[(row['month'],k)]+=float(row[k])*100000
invoices=[];anoms=[]
for (month,k),total in sorted(sums.items()):
    cents=round(total*100); parts=10; split=[cents//parts]*parts;split[-1]+=cents-sum(split)
    for j,c in enumerate(split):
        i=len(invoices)+1; inv=f'INV{i:05}';amt=c/100; po=f'PO{i:05}' if i%37 else '';gr=f'GR{i:05}' if i%41 else '';extra=amt if i%113==0 else 0; duplicate=int(i%113==0); payment=amt+extra; invoices.append(dict(invoice_id=inv,supplier_id=f'S{(i%80)+1:03}',purchase_order_id=po,invoice_date=month+'-05',invoice_amount=amt,payment_date=month+'-25',payment_amount=payment,expense_category=k,department='Manufacturing' if 'mfg' in k or 'direct' in k else 'Operations',approval_status='Approved',goods_receipt_reference=gr,duplicate_invoice_indicator=0,reconciliation_status='Exception' if extra else 'Matched',simulated_duplicate_payment=duplicate));anoms.append(dict(invoice_id=inv,missing_po=int(not po),missing_receipt=int(not gr),payment_variance=rnd(payment-amt),duplicate_payment_review=duplicate,review_status='Review' if extra or not po or not gr else 'No exception'))
save('corporate_invoice_dataset',invoices);save('expected_invoice_anomalies',anoms)
assert all(abs(t['account_balance_after']-t['account_balance_before']-(t['transaction_amount'] if t['transaction_type']=='Credit' else -t['transaction_amount']))<.011 for t in trans)
assert abs(sum(x['invoice_amount'] for x in invoices)-211000000)<1
assert all(0<=x['recovered_amount']<=x['gross_fraud_loss'] for x in labels)
print(json.dumps(metrics));print('corporate',sum(x['invoice_amount'] for x in invoices),sum(x['payment_variance'] for x in anoms));print('stress',sr[-1]);print('thresholds',tc)
