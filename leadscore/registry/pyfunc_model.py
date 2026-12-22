"""MLflow pyfunc wrapper, logged as a "model from code" (MLflow's recommended way, instead of
pickling a Python object). It lets MLflow itself load and run a registered model, e.g. with
`mlflow models serve`. The API doesn't use it: it loads the ModelBundle directly."""

from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from leadscore.training.bundle import ModelBundle


class LeadScorePyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context) -> None:
        self.bundle = ModelBundle.load(Path(context.artifacts["bundle"]))

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None) -> np.ndarray:
        return self.bundle.predict_proba(model_input)


mlflow.models.set_model(LeadScorePyfunc())
