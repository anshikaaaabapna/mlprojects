import os
import sys
from dataclasses import dataclass

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")


class ModelTrainer:
    def __init__(self):
        self.config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Splitting data")

            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            # ✅ Models
            models = {
                "RandomForest": RandomForestRegressor(),
                "GradientBoosting": GradientBoostingRegressor(),
                "LinearRegression": LinearRegression()
            }

            # ✅ Hyperparameters
            params = {
                "RandomForest": {
                    "n_estimators": [50, 100],
                    "max_depth": [None, 10],
                },
                "GradientBoosting": {
                    "learning_rate": [0.01, 0.1],
                    "n_estimators": [50, 100],
                },
                "LinearRegression": {}
            }

            best_model = None
            best_score = -1
            best_model_name = ""

            # ✅ Loop through models
            for name in models:
                logging.info(f"Training {name}")

                model = models[name]
                param_grid = params[name]

                if param_grid:
                    gs = GridSearchCV(model, param_grid, cv=3, n_jobs=-1)
                    gs.fit(X_train, y_train)
                    model = gs.best_estimator_
                else:
                    model.fit(X_train, y_train)

                # Evaluate
                y_pred = model.predict(X_test)
                score = r2_score(y_test, y_pred)

                logging.info(f"{name} R2 Score: {score}")

                if score > best_score:
                    best_score = score
                    best_model = model
                    best_model_name = name

            logging.info(f"Best Model: {best_model_name} with score {best_score}")

            if best_score < 0.6:
                raise CustomException("No good model found", sys)

            # ✅ Save model
            print("Saving model...")
            save_object(self.config.trained_model_file_path, best_model)

            return best_score

        except Exception as e:
            raise CustomException(e, sys)