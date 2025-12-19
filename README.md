# Machine Learning Projects (Course Portfolio)

Four self-contained assignments spanning exploratory analysis, classical predictive modeling, sequence forecasting, and generative data augmentation. Each folder pairs a PDF write-up with an executable notebook and the supporting data/artifacts.

## Repository Map
- `exploratory_data_analysis_covariance_kernel_methods_matrix_decomposition/` — EDA on telescope measurements plus covariance, kernel construction, PCA/kernel PCA, and SVD.
- `predictive_modeling_cardiovascular_medicine/` — Regression and classification pipelines for heart-failure severity and outcomes.
- `forecasting_sea_surface_height_rnn_lstm_transformer_models/` — Multivariate time-series forecasting of Gulf of America sea-surface height with recurrent and attention-based models.
- `ship_classification_data_augmentation_diffusion_models_vae/` — Ship sound classification with CNN/Transformer baselines and generative augmentation via VAE and diffusion models.

## Project Overviews

### 1) Exploratory Data Analysis, Covariance, Kernel Methods, and Matrix Decomposition
- Dataset: telescope particle-measurement features (`telescope_data.csv`).
- Core work: scatter plots, mean-centering, covariance estimation, and eigen-analysis to understand feature correlations.
- Models/Methods: manual kernel matrix construction (linear, polynomial, RBF, distance-based, and hybrid kernels), PCA and kernel PCA for dimensionality reduction, and SVD-based matrix factorization.
- Deliverables: annotated notebook plus `Assignment 1` PDF summarizing insights from covariance structure and component loadings.

### 2) Predictive Modeling in Cardiovascular Medicine
- Dataset: heart failure clinical records with engineered severity labels.
- Regression track: linear regression, ridge, lasso, and kernel regression to predict continuous severity; evaluation via train/test splits and error metrics.
- Classification track: logistic regression (MLE-based), comparison against alternative classifiers, and threshold-based evaluation.
- Deliverables: notebook and `Assignment 2` PDF discussing feature effects, regularization impacts, and model selection.

### 3) Forecasting Sea Surface Height (SSH) with RNN, LSTM, and Transformer Models
- Dataset: weekly SSH principal components derived from Gulf of America observations (`weeklyData.mat`).
- Pipeline: PCA for dimensionality reduction, sliding-window sequence creation, and multi-step forecasting on top PCs.
- Models: vanilla RNN baseline, LSTM variant, and a Transformer-style sequence-to-sequence forecaster; trained with MSE loss and compared via forecast-vs-true visualizations (GIFs provided).
- Deliverables: notebook plus `Assignment 3` PDF outlining model setups and forecasting performance.

### 4) Ship Classification with Data Augmentation, Diffusion Models, and VAE
- Dataset: audio-derived mel-spectrograms for multiple vessel classes (e.g., `SpeedBoat`, `UUV`, `Other`).
- Baselines: CNN classifier and Transformer-based classifier trained on raw spectrograms.
- Generative augmentation: Variational Autoencoder (VAE) and diffusion model pipelines to synthesize additional spectrograms, followed by retraining/evaluating classifiers on the enriched dataset.
- Deliverables: notebook and `Assignment 4` PDF with comparative metrics and augmentation visualizations.


