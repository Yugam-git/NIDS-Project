import joblib, numpy as np, pandas as pd, shap

rf = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
le = joblib.load("label_encoder.pkl")
features = joblib.load("features.pkl")

df = pd.read_csv("sample_traffic.csv").head(1)
X = scaler.transform(df[features].replace([np.inf, -np.inf], np.nan).fillna(0))

pred = rf.predict(X)[0]
print("Prediction:", le.classes_[pred])

sv = np.array(shap.TreeExplainer(rf).shap_values(X))
vals = sv[pred][0] if sv.shape[0] == len(le.classes_) else sv[0, :, pred]

top = pd.DataFrame({"Feature": features, "Impact": vals})
top = top.reindex(top["Impact"].abs().sort_values(ascending=False).index).head(10)
print(top)