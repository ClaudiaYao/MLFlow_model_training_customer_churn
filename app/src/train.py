
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import root_mean_squared_error, r2_score
import matplotlib.pyplot as plt
import mlflow
import pandas as pd 
from mlflow.models.signature import infer_signature
from sklearn.metrics import log_loss, accuracy_score, roc_auc_score
from app.config import setting


# ======================
# Modeling Tune HyperParameters (sklearn)
# ======================

def apply_randomforest_with_RandomizedSearchCV(df_train_X: pd.DataFrame, train_y: pd.Series, seed=42):

    RF = RandomForestClassifier(random_state=seed)

    parameters = [{'n_estimators' : [20, 40, 60, 80],
                    'max_depth'    : [10, 20, 30, 40, 50],
                    'max_features' : [0.9, 0.7, 0.5],
                    'min_samples_split': [2, 4, 6],
                    }]

    grid_RF = RandomizedSearchCV(estimator=RF, param_distributions= parameters, cv = 5, n_jobs=-1)
    grid_RF.fit(df_train_X, train_y)

    print(" Results from Randomized Search " )
    print("\n The best estimator across ALL searched params:\n",grid_RF.best_estimator_)
    print("\n The best score across ALL searched params:\n",grid_RF.best_score_)
    print("\n The best parameters across ALL searched params:\n",grid_RF.best_params_)

    best_estimator = grid_RF.best_estimator_
    best_estimator.fit(df_train_X, train_y)
    train_predictions = best_estimator.predict(df_train_X)

    rmse_train = root_mean_squared_error(train_y, train_predictions)
    print("training rmse:", rmse_train)
    train_r2 = r2_score(train_y, train_predictions)
    print(train_r2)

    return grid_RF.best_estimator_, grid_RF.best_params_, grid_RF.best_score_


def apply_XGBBoosting_with_RandomizedSearchCV(df_train_X: pd.DataFrame, train_y: pd.Series, seed=42):
    param_grid = {
        'max_depth': [3, 5, 7, 10, 15],
        'learning_rate': [0.01, 0.03, 0.06, 0.1],
        'n_estimators': [200, 300, 500],
        'gamma': [0, 1, 5],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'reg_alpha': [0, 1, 10],
        'reg_lambda': [0, 1, 10]
    }

    search = RandomizedSearchCV(
        XGBClassifier(objective='binary:logistic', random_state=seed),
        param_distributions=param_grid,
        n_iter=30,
        scoring='neg_log_loss',
        cv=5,
        verbose=1,
        n_jobs=-1
    )
    
    search.fit(df_train_X, train_y)

    # best_estimator = search.best_estimator_
    # best_estimator.fit(df_train_X, train_y)
    # train_predictions = best_estimator.predict(df_train_X)

    # rmse_train = root_mean_squared_error(train_y, train_predictions)
    # print("training rmse:", rmse_train)
    # train_r2 = r2_score(train_y, train_predictions)
    # print(train_r2)

    return search.best_estimator_, search.best_params_, search.best_score_


def train_with_model(X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, model_type ="xgb", seed=42):
    
    # train the model
    print("train the model and choose the best parameters ...")
    if model_type.lower() == "rf":
        best_model, best_params, _ = apply_randomforest_with_RandomizedSearchCV(X_train, y_train,  seed=seed)
        model_flavor = "random_forest"
    else:
        best_model, best_params, _ = apply_XGBBoosting_with_RandomizedSearchCV(X_train, y_train, seed=seed)
        # xgboost flavor keeps booster + conda env; works well on Databricks
        model_flavor = "xgboost"

    # Predictions & metrics depending on model flavor
    if model_flavor == "random_forest" or model_flavor == "xgboost":

            
        # Fit the best model again with eval_set using processed data
        best_model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train), (X_val, y_val)],
            # eval_metric='logloss',
            verbose=False
        )
        
        # Get probability predictions for proper log-loss computation
        eval_result = best_model.evals_result()



        # classification metrics
        train_proba = best_model.predict_proba(X_train)[:, 1]
        val_proba = best_model.predict_proba(X_val)[:, 1]
        test_proba = best_model.predict_proba(X_test)[:, 1]

        train_pred = best_model.predict(X_train)
        val_pred = best_model.predict(X_val)
        test_pred = best_model.predict(X_test)
        metrics = {
            "logloss_train": log_loss(y_train, train_proba),
            "logloss_val": log_loss(y_val, val_proba),
            "logloss_test": log_loss(y_test, test_proba),
            "rocauc_train": roc_auc_score(y_train, train_proba),
            "rocauc_val": roc_auc_score(y_val, val_proba),
            "rocauc_test": roc_auc_score(y_test, test_proba),
            "accuracy_train": accuracy_score(y_train, train_pred),
            "accuracy_val": accuracy_score(y_val, val_pred),
            "accuracy_test": accuracy_score(y_test, test_pred),
        }
    
    parameters = {}
    for k, v in best_params.items():
        parameters[k] = v
        
    # parameters to be saved
    parameters["n_train"] = len(X_train)
    parameters["n_val"] = len(X_val)
    parameters["n_test"] = len(X_test)
    parameters["feature_count"] = len(X_train.columns)
    parameters["seed"] = seed
    parameters['model_type'] = model_flavor
    
    signature = infer_signature(X_train, y_train)

    # 3. Create input example
    input_example = X_train.head(10)
    # input_example = mlflow.data.from_pandas(input_example)
    input_example = input_example.to_dict(orient="records")
    feature_names = "\n".join(X_train.columns)

    return best_model, parameters, metrics, signature, input_example, feature_names, eval_result


def generate_evaluation_chart(evals_result: dict):
    """Generate evaluation chart data from evals_result."""
    try: 
        epochs = len(evals_result['validation_0']['logloss'])
        x_axis = range(0, epochs)

        # Plot Log Loss trend
        plt.figure(figsize=(8, 5))
        plt.plot(x_axis, evals_result['validation_0']['logloss'], label='Train Log Loss')
        plt.plot(x_axis, evals_result['validation_1']['logloss'], label='Validation Log Loss')
        plt.xlabel('Boosting Round')
        plt.ylabel('Log Loss')
        plt.title('Training and Validation Log Loss per Boosting Round')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        saved_path = setting.data_dir / "log_loss_curve.png"
        plt.savefig(saved_path)  # Save the plot
        plt.close()

        return saved_path
    except Exception as e:
        print(f"Error generating evaluation chart: {e}")
        return None