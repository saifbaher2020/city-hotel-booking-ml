"""Train the approved Milestone 1 development baselines; never evaluate test data."""
import json
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, silhouette_score, davies_bouldin_score)
from threadpoolctl import threadpool_limits
from modeling_pipeline import ROOT, load_development, make_pipeline

OUT = ROOT / 'outputs' / 'baselines_final'

def main():
    for task, models in {
        'regression': {'dummy': DummyRegressor(strategy='mean'), 'linear_regression': LinearRegression()},
        'classification': {'dummy': DummyClassifier(strategy='most_frequent'), 'logistic_regression': LogisticRegression(max_iter=1000, solver='lbfgs', random_state=42)},
        'clustering': {'minibatch_kmeans': MiniBatchKMeans(n_clusters=3, random_state=42, batch_size=1024, n_init=10, max_iter=100)}
    }.items():
        X,y,V,vy,groups = load_development(task)
        folder = OUT / task
        folder.mkdir(parents=True, exist_ok=True)
        rows=[]
        print(f'\n{task.upper()} | train={X.shape} | validation={V.shape}', flush=True)
        for name, model in models.items():
            pipe=make_pipeline(task,model)
            start=perf_counter()
            pipe.fit(X,y) if y is not None else pipe.fit(X)
            seconds=perf_counter()-start
            prep=pipe.named_steps['preprocessor']
            row={'Model':name,'TrainingRows':len(X),'Features':X.shape[1], 'PreparedFeatures':len(prep.get_feature_names_out()),'TrainingSeconds':seconds}
            if task=='regression':
                p=pipe.predict(V)
                assert np.isfinite(p).all()
                row.update(Rows=len(V),MAE=mean_absolute_error(vy,p),RMSE=np.sqrt(mean_squared_error(vy,p)),R2=r2_score(vy,p))
                pd.DataFrame({'OriginalRowIndex':V.index,'ActualADR':vy.to_numpy(),'PredictedADR':p}).to_csv(folder/f'{name}_predictions.csv',index=False)
            elif task=='classification':
                p=pipe.predict(V); prob=pipe.predict_proba(V)[:,1]
                assert np.isfinite(prob).all()
                row.update(Rows=len(V),Accuracy=accuracy_score(vy,p),Precision=precision_score(vy,p,zero_division=0),Recall=recall_score(vy,p,zero_division=0),F1=f1_score(vy,p,zero_division=0),ROC_AUC=roc_auc_score(vy,prob))
                pd.DataFrame({'OriginalRowIndex':V.index,'ActualIsCanceled':vy.to_numpy(),'Prediction':p,'Probability':prob}).to_csv(folder/f'{name}_predictions.csv',index=False)
                pd.DataFrame(confusion_matrix(vy,p,labels=[0,1]),index=['Actual_0','Actual_1'],columns=['Predicted_0','Predicted_1']).to_csv(folder/f'{name}_confusion_matrix.csv')
            else:
                labels=pipe.predict(X)
                sample=np.random.default_rng(42).choice(len(X),size=min(2000,len(X)),replace=False)
                Z=prep.transform(X.iloc[sample]); ls=labels[sample]
                assert 1<len(np.unique(ls))<len(ls)
                row.update(Rows=len(sample),K=3,SilhouetteScore=silhouette_score(Z,ls),DaviesBouldinIndex=davies_bouldin_score(Z.toarray() if hasattr(Z,'toarray') else Z,ls),Inertia=pipe.named_steps['model'].inertia_)
                pd.DataFrame({'OriginalRowIndex':X.index,'Cluster':labels}).to_csv(folder/'cluster_assignments.csv',index=False)
                profiles=X.assign(Cluster=labels).groupby('Cluster').agg({c:'mean' for c in X.select_dtypes(include='number').columns})
                profiles.insert(0,'Count',pd.Series(labels).value_counts())
                profiles.to_csv(folder/'cluster_profiles.csv')
                for col in X.select_dtypes(exclude='number').columns:
                    pd.crosstab(labels,X[col],normalize='index').to_csv(folder/f'cluster_profile_{col}.csv')
            joblib.dump(pipe,folder/f'{name}_pipeline.joblib')
            reloaded=joblib.load(folder/f'{name}_pipeline.joblib')
            sample_x=X.iloc[:10]
            np.testing.assert_allclose(pipe.predict(sample_x),reloaded.predict(sample_x))
            rows.append(row)
        pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
        (folder/'features.json').write_text(json.dumps(list(X.columns),indent=2),encoding='utf-8')
        print(pd.DataFrame(rows).round(4).to_string(index=False),flush=True)
    print(f'\nSaved: {OUT}\nAll pipeline reload checks passed. No final test evaluation. Previous baseline outputs unchanged.')

if __name__=='__main__':
    with threadpool_limits(limits=4):
        main()
