# FloodVision — Flooded Area and Infrastructure Detection

## Project Overview

FloodVision is a deep learning-based flood-affected infrastructure assessment system using pre-event and post-event satellite imagery from the SpaceNet8 dataset.

The project focuses on detecting flooded and non-flooded buildings and roads using traditional image differencing and deep learning-based semantic segmentation.

## Implemented Features

- Satellite image pairing
- Geospatial image alignment
- Ground-truth segmentation mask generation
- Traditional image differencing
- U-Net-based infrastructure segmentation
- Weighted BCE and Dice loss
- Interactive Streamlit dashboard
- Custom GeoTIFF image uploads
- Model performance visualization
- Downloadable prediction overlays
- Image-quality diagnostics

## Technology Stack

Python, PyTorch, Rasterio, NumPy, Pandas, Shapely, Matplotlib, Streamlit, Jupyter Notebook and VS Code.

## Installation

1. Clone this GitHub repository.
2. Open the project folder in VS Code.
3. Create a Python 3.11 virtual environment.
4. Install the dependencies using requirements.txt.
5. Download the SpaceNet8 dataset.
6. Place the dataset inside the data directory.
7. Ensure the required trained checkpoints are present in the models directory.
8. Launch the Streamlit application.

## Dataset

The dataset is not included in this repository due to its size.

Download it from:
https://www.kaggle.com/datasets/broush/spacenet8-floods

The Germany_Training_Public folder must be placed inside the data directory.

Additional SpaceNet8 regions are planned for integration.

## Running the Application

Execute the following command from the project directory:

`python -m streamlit run app.py`

Open http://localhost:8501 in your browser.

## Current Project Status

Phase 2 — Preliminary implementation and working research prototype.

The existing U-Net models are trained on Germany imagery. Their results are preliminary and require further optimization.

## Future Work

- Louisiana dataset integration
- Temporal feature fusion
- Siamese U-Net architecture
- Multi-task learning
- Infrastructure-aware optimization
- Cross-region generalization analysis
- Final model evaluation and research publication