import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier


def load_and_preprocess(path):
    df = pd.read_csv(path)
    # Basic feature engineering to match deployment app
    df['FamilySize'] = df['SibSp'].fillna(0).astype(int) + df['Parch'].fillna(0).astype(int) + 1
    df['Sex_male'] = (df['Sex'].str.lower() == 'male').astype(int)
    df['Embarked_Q'] = (df['Embarked'].str.upper() == 'Q').astype(int)
    df['Embarked_S'] = (df['Embarked'].str.upper() == 'S').astype(int)

    # Fill Age with median
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    age_median = df['Age'].median()
    df['Age'] = df['Age'].fillna(age_median)

    # Fill Fare NA with 0
    df['Fare'] = pd.to_numeric(df['Fare'], errors='coerce').fillna(0.0)

    features = [
        'Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'FamilySize',
        'Sex_male', 'Embarked_Q', 'Embarked_S'
    ]

    X = df[features].copy()
    y = df['Survived'].astype(int)
    return X, y


def train_and_save(train_csv, out_path):
    X, y = load_and_preprocess(train_csv)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    # Ensure output directory exists
    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    joblib.dump(model, out_path)
    print(f"Saved model to: {out_path}")


if __name__ == '__main__':
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    train_csv = os.path.join(repo_root, 'Titanic-ML-Model-Comparison', 'data', 'train.csv')
    out_model = os.path.join(os.path.dirname(__file__), 'best_titanic_model.pkl')
    if not os.path.exists(train_csv):
        # try alternative relative path
        train_csv = os.path.join(repo_root, 'Titanic-ML-Model-Comparison', 'data', 'train.csv')

    train_and_save(train_csv, out_model)
