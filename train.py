import os, json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,classification_report,confusion_matrix,ConfusionMatrixDisplay
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import joblib

DATA="data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
def preprocessor(X):
    nums=X.select_dtypes(include="number").columns.tolist()
    cats=X.select_dtypes(exclude="number").columns.tolist()
    num=Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    cat=Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num",num,nums),("cat",cat,cats)])
def score(model,X,y):
    p=model.predict(X); prob=model.predict_proba(X)[:,1]
    return {"accuracy":float(accuracy_score(y,p)),"precision":float(precision_score(y,p,zero_division=0)),
            "recall":float(recall_score(y,p,zero_division=0)),"f1":float(f1_score(y,p,zero_division=0)),
            "roc_auc":float(roc_auc_score(y,prob))}
def main():
    if not os.path.exists(DATA):
        raise FileNotFoundError(f"Place Telco CSV at {DATA}; see README.md")
    os.makedirs("artifacts",exist_ok=True)
    df=pd.read_csv(DATA)
    if "customerID" in df: df=df.drop(columns="customerID")
    df["TotalCharges"]=pd.to_numeric(df["TotalCharges"],errors="coerce")
    df["Churn"]=df["Churn"].map({"Yes":1,"No":0}).astype(int)
    X,y=df.drop(columns="Churn"),df["Churn"]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    models={"Logistic Regression":LogisticRegression(max_iter=2000,class_weight="balanced"),
            "Random Forest":RandomForestClassifier(n_estimators=300,random_state=42,class_weight="balanced"),
            "Gradient Boosting":GradientBoostingClassifier(random_state=42)}
    results={}
    for name,est in models.items():
        pipe=Pipeline([("prep",preprocessor(Xtr)),("model",est)])
        pipe.fit(Xtr,ytr); results[name]=score(pipe,Xte,yte)
    lr=Pipeline([("prep",preprocessor(Xtr)),("model",LogisticRegression(max_iter=2000,class_weight="balanced"))])
    grid=GridSearchCV(lr,{"model__C":[.01,.1,1,10]},scoring="f1",
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42),n_jobs=-1)
    grid.fit(Xtr,ytr); best=grid.best_estimator_; results["Tuned Logistic Regression"]=score(best,Xte,yte)
    results["Tuned Logistic Regression"]["best_params"]=grid.best_params_
    print(json.dumps(results,indent=2))
    print(classification_report(yte,best.predict(Xte),target_names=["No Churn","Churn"]))
    with open("artifacts/model_metrics.json","w") as f: json.dump(results,f,indent=2)
    joblib.dump(best,"artifacts/tuned_logistic_regression.joblib")
    ConfusionMatrixDisplay(confusion_matrix(yte,best.predict(Xte)),display_labels=["No Churn","Churn"]).plot(cmap="Blues")
    plt.tight_layout(); plt.savefig("artifacts/confusion_matrix.png",dpi=160); plt.close()
    # Exploratory clustering using numeric attributes only.
    numeric=X.select_dtypes(include="number")
    if len(numeric.columns):
        arr=SimpleImputer(strategy="median").fit_transform(numeric)
        arr=StandardScaler().fit_transform(arr)
        labels=KMeans(n_clusters=4,random_state=42,n_init=10).fit_predict(arr)
        summary=pd.DataFrame({"segment":labels,"churn":y.to_numpy()}).groupby("segment").agg(
            customers=("churn","size"),churn_rate=("churn","mean")).reset_index()
        summary.to_csv("artifacts/segment_summary.csv",index=False)
        print("Segment summary:\\n",summary)
if __name__=="__main__": main()
