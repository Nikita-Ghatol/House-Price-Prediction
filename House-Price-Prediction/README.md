# House Price Prediction Using Machine Learning

## Project overview
This project builds a regression model to estimate a house's price from its
area (square feet), number of bedrooms, number of bathrooms, and location.

> **Dataset note:** `dataset/house_data.csv` is a small synthetic demonstration
> dataset generated for this portfolio project. It is not real market data and
> model scores from it should not be presented as real-world performance.
> Replace it with a properly licensed real-estate dataset for a production-style
> analysis, and update this README with the dataset source and licence.

## Problem statement
House prices can vary with property size, facilities, and location. The goal is
to train and evaluate a regression model using these property features.

## Tech stack
- Python, Pandas, NumPy
- Scikit-learn
- Matplotlib / Seaborn (for exploratory analysis)
- Jupyter Notebook

## Repository structure
```text
House-Price-Prediction/
├── dataset/house_data.csv
├── notebooks/House_Price_Prediction.ipynb
├── src/train_model.py
├── images/
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup
Python 3.10+ is recommended.

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## Run the model
From the project root:
```bash
python src/train_model.py
```

The script:
1. Loads the CSV dataset.
2. Separates input features and target price.
3. Handles missing numeric and categorical values.
4. Scales numeric features and one-hot encodes location.
5. Splits data into training and testing sets.
6. Trains a Linear Regression model.
7. Reports MAE, RMSE, and R-squared (R²).
8. Saves the trained model under `models/`.

## Evaluation metrics
- **MAE:** average absolute prediction error; lower is better.
- **RMSE:** penalizes larger errors more strongly; lower is better.
- **R²:** proportion of target variation explained by the model; closer to 1
  can indicate a better fit, but must be interpreted with the test data context.

## Notebook
Open `notebooks/House_Price_Prediction.ipynb` in Jupyter to see data inspection,
exploratory analysis, model training, and evaluation.

## Future improvements
- Use a real, licensed housing dataset and document its source.
- Compare Linear Regression, Decision Tree, and Random Forest.
- Add cross-validation and hyperparameter tuning.
- Build a prediction API with FastAPI.
- Add automated tests and a CI workflow.

## Author
Nikita Ghatol, 
Github link - https://github.com/Nikita-Ghatol,
Linkedin Url - https://www.linkedin.com/in/nikita-ghatol-205b28343.
