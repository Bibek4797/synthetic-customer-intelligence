"""
src/models/gan/data_transformer.py
-----------------------------------
Mode-Specific Normalization & Tabular Data Transformer for CTGAN.

Implements:
1. Variational Gaussian Mixture Model (VGM / BayesianGaussianMixture) for continuous features.
   Converts non-Gaussian continuous scalars into:
   - Scalar value alpha representing normalized offset within assigned mode [-0.99, 0.99].
   - One-hot / softmax vector beta representing mode assignment probabilities across GMM components.
2. OneHotEncoder for categorical features.
3. Full reverse inverse_transform mapping generated representations back to real domain DataFrames.
"""

import numpy as np
import pandas as pd
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import OneHotEncoder


class DataTransformer:
    def __init__(self, max_clusters: int = 10, epsilon: float = 0.005):
        self.max_clusters = max_clusters
        self.epsilon = epsilon
        self.num_cols = []
        self.cat_cols = []
        self.components = []
        self.output_dimensions = 0
        self.output_info = []

    def fit(self, df: pd.DataFrame, num_cols: list, cat_cols: list):
        """Fits VGM GMM models on continuous features and OHE on categorical features."""
        self.num_cols = num_cols
        self.cat_cols = cat_cols
        self.components = []
        self.output_info = []
        self.output_dimensions = 0

        # 1. Fit Continuous VGM GMM models
        for col in num_cols:
            bgm = BayesianGaussianMixture(
                n_components=self.max_clusters,
                weight_concentration_prior_type="dirichlet_process",
                weight_concentration_prior=0.001,
                n_init=1,
                random_state=42
            )
            data_col = df[[col]].values
            bgm.fit(data_col)
            
            # Select active components
            weights = bgm.weights_
            active_modes = np.where(weights > self.epsilon)[0]
            if len(active_modes) == 0:
                active_modes = np.array([np.argmax(weights)])
                
            means = bgm.means_.reshape(-1)[active_modes]
            stds = np.sqrt(bgm.covariances_.reshape(-1))[active_modes]
            stds = np.maximum(stds, 1e-6)
            
            comp_info = {
                "name": col,
                "type": "continuous",
                "bgm": bgm,
                "active_modes": active_modes,
                "num_modes": len(active_modes),
                "means": means,
                "stds": stds
            }
            self.components.append(comp_info)
            
            # 1 scalar alpha + num_modes one-hot beta
            self.output_info.append(("continuous", 1, len(active_modes)))
            self.output_dimensions += (1 + len(active_modes))

        # 2. Fit Categorical OneHotEncoders
        for col in cat_cols:
            ohe = OneHotEncoder(sparse_output=False)
            ohe.fit(df[[col]])
            categories = ohe.categories_[0]
            num_categories = len(categories)
            
            comp_info = {
                "name": col,
                "type": "categorical",
                "ohe": ohe,
                "categories": categories,
                "num_categories": num_categories
            }
            self.components.append(comp_info)
            
            self.output_info.append(("categorical", num_categories))
            self.output_dimensions += num_categories

        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transforms DataFrame into continuous (alpha, beta) and categorical one-hot vectors."""
        output = []

        for comp in self.components:
            col_name = comp["name"]
            col_data = df[col_name].values
            
            if comp["type"] == "continuous":
                means = comp["means"]
                stds = comp["stds"]
                num_modes = comp["num_modes"]
                
                # Compute distance to each mode mean in std units
                vals = col_data.reshape(-1, 1)
                dist = np.abs(vals - means) / (4.0 * stds)
                mode_assigned = np.argmin(dist, axis=1)
                
                # Compute alpha (offset within assigned mode)
                selected_means = means[mode_assigned]
                selected_stds = stds[mode_assigned]
                alpha = (col_data - selected_means) / (4.0 * selected_stds)
                alpha = np.clip(alpha, -0.99, 0.99).reshape(-1, 1)
                
                # Compute beta (one-hot assigned mode)
                beta = np.zeros((len(df), num_modes))
                beta[np.arange(len(df)), mode_assigned] = 1.0
                
                output.append(alpha)
                output.append(beta)
            else:
                ohe = comp["ohe"]
                cat_ohe = ohe.transform(df[[col_name]])
                output.append(cat_ohe)

        return np.hstack(output).astype(np.float32)

    def inverse_transform(self, data: np.ndarray) -> pd.DataFrame:
        """Inverse transforms generated vector data back into real domain pandas DataFrame."""
        result_df = pd.DataFrame()
        curr_idx = 0

        for comp in self.components:
            col_name = comp["name"]
            
            if comp["type"] == "continuous":
                num_modes = comp["num_modes"]
                means = comp["means"]
                stds = comp["stds"]
                
                alpha = data[:, curr_idx]
                curr_idx += 1
                
                beta_logits = data[:, curr_idx: curr_idx + num_modes]
                curr_idx += num_modes
                
                # Assign mode via argmax
                mode_assigned = np.argmax(beta_logits, axis=1)
                selected_means = means[mode_assigned]
                selected_stds = stds[mode_assigned]
                
                # Reconstruct scalar x = alpha * 4 * std + mean
                recon_x = alpha * 4.0 * selected_stds + selected_means
                result_df[col_name] = recon_x
            else:
                num_cat = comp["num_categories"]
                cat_logits = data[:, curr_idx: curr_idx + num_cat]
                curr_idx += num_cat
                
                class_idx = np.argmax(cat_logits, axis=1)
                categories = comp["categories"]
                recon_cat = categories[class_idx]
                result_df[col_name] = recon_cat

        return result_df
