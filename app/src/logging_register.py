
import joblib
from mlflow.exceptions import RestException
import mlflow
from app.config import setting
from app import config 
import joblib
        
def log_register_model(
    model,
    preprocessor_model,
    model_name,
    model_type,
    metrics: dict,
    parameters: dict,
    artifact_chart_path,
    signature,
    input_example,
    input_example_gt_output,    
    register=True
):
    """Log model .pth artifact to S3 via MLflow (no PyFunc)."""

    mlflow.set_tracking_uri(setting.mlflow_uri)
    client = mlflow.tracking.MlflowClient()

    print("🔄 Logging model artifact to S3...")

    mlflow.set_experiment(setting.experiment_name)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        parameters["run_id"] = run_id

        # Metrics & params
        mlflow.log_metrics(metrics)
        mlflow.log_params(parameters)
        # mlflow.log_inputs(input_example)
    
        mlflow.set_tag("author", "Claudia")
        mlflow.set_tag("model_type", model_type)

        print(f"Artifact URI: {mlflow.get_artifact_uri()}")

        # Log evaluation chart if exists
        if artifact_chart_path:
            print("Logging evaluation chart artifacts...", artifact_chart_path)
            mlflow.log_artifact(artifact_chart_path)

        # -------------------------------
        # 🔑 Save model
        # -------------------------------
        

        local_model_path = setting.data_dir / f"{model_name}.joblib"
        joblib.dump(model, local_model_path)
        print(f"Saving model to {local_model_path}")

        local_preprocessor_path = setting.data_dir / "preprocessor.joblib"
        joblib.dump(preprocessor_model, local_preprocessor_path)
        print(f"Saving preprocessor to {local_preprocessor_path}")


        # Log to MLflow artifact store (S3)
        mlflow.log_artifact(str(local_model_path), artifact_path="model")
        mlflow.log_artifact(str(local_preprocessor_path), artifact_path="preprocessor")
        print("✅ Model artifact logged to S3.")

        # Log model signature and input example
        mlflow.log_dict(signature.to_dict(), "model_signature.json")
        mlflow.log_dict({"input_example": input_example}, "input_example.json")
        mlflow.log_dict({"input_example_gt_output": input_example_gt_output}, "input_example_gt_output.json")

        # -------------------------------
        # Optional: Registry entry only
        # -------------------------------
        if register:

            try:
                client.get_registered_model(model_name)
            except RestException:
                client.create_registered_model(model_name)

            model_uri = f"runs:/{run_id}/model"
            mv = client.create_model_version(
                name=model_name,
                source=model_uri,
                run_id=run_id
            )

            print(f"✅ Registered model version: {mv.version}")

            client.set_registered_model_alias(
                name=model_name,
                alias="latest-model",
                version=mv.version,
            )

            return mv.version
        return None
