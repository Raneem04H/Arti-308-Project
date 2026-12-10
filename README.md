# ARTI 308 Project

## Project Overview
This project focuses on a machine learning workflow, including data preprocessing, model training, feature selection, and final model evaluation.

## Project Structure

- `data/` – Dataset used in the project.
- `figures/` – Figures and experimental results.
- `member4_outputs/` – Feature selection and final evaluation outputs.
- `Tests/` – Unit tests.
- `01_Data_Preprocessing.ipynb` – Data preprocessing.
- `02_Model_Training_and_Tuning.ipynb` – Model training and hyperparameter tuning.
- `03_Feature_Selection.ipynb` – Feature selection.
- `04_Final_Evaluation.ipynb` – Final model evaluation.
- `member4_feature_selection.py` – Feature selection functions.
- `requirements.txt` – Project dependencies.

## Dataset
The project uses the `student-por.csv` dataset.

## Machine Learning Models
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest

## Installation

Clone the repository:

```bash
git clone https://github.com/Raneem04H/Arti-308-Project.git
cd Arti-308-Project
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

Run the notebooks in the following order:

1. `01_Data_Preprocessing.ipynb`
2. `02_Model_Training_and_Tuning.ipynb`
3. `03_Feature_Selection.ipynb`
4. `04_Final_Evaluation.ipynb`

## Testing

Run the unit tests:

```bash
python -m unittest discover -s Tests
```

## Notes
- Keep the project folder structure unchanged.
- Run the notebooks in the specified order.
- The test dataset is reserved for final model evaluation.
