"""Helpers for promoting registered models."""

from mlflow.tracking import MlflowClient


def promote_model(model_name: str, version: str) -> None:
    """Transitions a registered model version to the Production stage.

    This action automatically archives any existing models currently in Production.

    Args:
        model_name: The registered name of the model in MLflow.
        version: The specific version number to promote.
    """
    client = MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage="Production",
        archive_existing_versions=True,
    )
    print(f"Sucess: '{model_name}' (Version {version}) is now in Production")
