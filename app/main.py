
import sys
from pathlib import Path
import pandas as pd 

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.src import logging_register
from app.config import setting
from app.src import train
from app.src import dataset_info, preprocess


# test the whole training, logging, registering and inference workflow end to end. Note that the test is not designed for unit testing but more for integration testing, as the training and inference pipeline are closely connected and depend on each other. The test will train a model, log and register it, and then do the inference with the same trained model.
model_type = "xgb"
raw_df = pd.read_csv(setting.data_dir / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
raw_df[dataset_info.output_label] = raw_df[dataset_info.output_label].map({"No": 0, "Yes": 1})

print("✅ Data loading test passed.")
preprocessor = preprocess.MyCustomPreprocessor(
    binary_cols=dataset_info.binary_cols,
    ohe_cols=dataset_info.ohe_cols,
    numeric_cols=dataset_info.numeric_cols
)
print("✅ Preprocessor initialization test passed.")

train_df, val_df, test_df = dataset_info.split_raw_data(raw_df, seed=42)
y_train = train_df[dataset_info.output_label]
X_train = train_df.drop([dataset_info.output_label] + dataset_info.not_included_feature_labels, axis = 1)
y_val = val_df[dataset_info.output_label]
X_val = val_df.drop([dataset_info.output_label] + dataset_info.not_included_feature_labels, axis=1)
y_test = test_df[dataset_info.output_label]
X_test = test_df.drop([dataset_info.output_label] + dataset_info.not_included_feature_labels, axis=1)
print("✅ Data splitting test passed.")

X_train_transformed = preprocessor.fit_transform(X_train, y_train)
X_val_transformed = preprocessor.transform(X_val)
X_test_transformed = preprocessor.transform(X_test)

print("✅ Data preprocessing test passed and preprocessor is saved.")

best_model, parameters, metrics, signature, _, feature_names, eval_result = train.train_with_model(X_train_transformed, y_train, X_val_transformed, y_val, X_test_transformed, y_test, model_type=model_type) 
print("✅ Model training test passed.")

chart_saved_path = train.generate_evaluation_chart(eval_result)
print("generated loss trend chart:", chart_saved_path)

if model_type == "xgb":
    model_type_complete_name = "XGBoost"
elif model_type == "rf":
    model_type_complete_name = "Random Forest"

# here we use the original input example instead of the transformed one, as the inference will be done with the original input data and the preprocessor will be applied in the inference pipeline. So we want to make sure the input example is consistent with the inference input data.
original_input_example = X_train.head(10)
    # input_example = mlflow.data.from_pandas(input_example)
original_input_example = original_input_example.to_dict(orient="records")
original_input_example_gt_output = y_train.head(10).tolist()
logging_register.log_register_model(best_model, preprocessor, setting.model_name, model_type_complete_name, metrics, parameters, chart_saved_path, signature, original_input_example, original_input_example_gt_output, register=True)
print("✅ Model logging and registration test passed.")




