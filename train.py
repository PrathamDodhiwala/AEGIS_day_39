from pathlib import Path
import pandas as pd,numpy as np,json
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,IsolationForest
from sklearn.metrics import roc_auc_score,average_precision_score
R=Path(__file__).resolve().parents[1]; D=R/'reference'; t=pd.read_csv(D/'transaction_dataset.csv'); y=pd.read_csv(D/'fraud_outcome_labels.csv'); f=pd.read_csv(D/'financial_features.csv'); d=t.merge(f,on='transaction_id').merge(y[['transaction_id','fraud_outcome','label_mature_date']],on='transaction_id'); print(d.fraud_outcome.value_counts()); print(d.label_mature_date.head());
cols=['transaction_amount','account_age','historical_transaction_frequency','historical_average_transaction_amount','transaction_count_previous_hour','transaction_count_previous_24_hours','transaction_value_previous_24_hours','new_device_indicator','new_beneficiary_indicator','previous_failed_transaction_count','historical_merchant_relationship','refund_indicator','amount_ratio','amount_zscore','merchant_concentration','channel_concentration']
held=d.account_id.str.extract(r'(\d+)')[0].astype(int)%5==0
train=d[(d.label_mature_date<'2026-01-01')&~held]; test=d[(d.transaction_timestamp>='2026-01-01')&held]; X=train[cols].replace([np.inf,-np.inf],np.nan); Z=test[cols].replace([np.inf,-np.inf],np.nan); results=[]
for name,m in [('Logistic regression',LogisticRegression(class_weight='balanced',max_iter=500)),('Random forest',RandomForestClassifier(n_estimators=60,max_depth=8,class_weight='balanced',random_state=39,n_jobs=2)),('Isolation forest',IsolationForest(n_estimators=50,random_state=39,n_jobs=2))]:
 p=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),m); p.fit(X,train.fraud_outcome); s=-p.decision_function(Z) if name=='Isolation forest' else p.predict_proba(Z)[:,1]; results.append(dict(model=name,roc_auc=roc_auc_score(test.fraud_outcome,s),average_precision=average_precision_score(test.fraud_outcome,s)))
(R/'model_results.json').write_text(json.dumps(dict(train=len(train),test=len(test),test_fraud=int(test.fraud_outcome.sum()),method='Training labels mature before Jan 2026; test Jan–Mar 2026, held-out accounts. Retrospective labels; no calibration or threshold tuning.',results=results),indent=2)); print(results)
