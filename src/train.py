import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE


def train():

    
    df = pd.read_csv("data/creditcard.csv")

    print("Dataset shape:", df.shape)

    
    X = df.drop("Class", axis=1)
    y = df["Class"]

    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Before SMOTE")
    print("Fraud count:", sum(y_train))

    smote = SMOTE(random_state=42)

    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    print("After SMOTE")
    print("Fraud count:", sum(y_train_res))

    
    model = LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=8,
        num_leaves=64,
        class_weight="balanced"
    )

    model.fit(X_train_res, y_train_res)

    
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, preds)
    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print("\nModel Performance")
    print("----------------------")
    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1 Score :", f1)
    print("AUC      :", auc)

    importance = model.feature_importances_

    feature_names = X.columns

    print("\nTop Important Features")

    feature_importance = pd.DataFrame({
        "feature": feature_names,
        "importance": importance
    })

    feature_importance = feature_importance.sort_values(
        by="importance",
        ascending=False
    )

    print(feature_importance.head(10))

    
    joblib.dump(model, "models/model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    print("\nModel saved successfully")


if __name__ == "__main__":
    train()