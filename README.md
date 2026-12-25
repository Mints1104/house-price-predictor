# House Price Predictor

Predicts house sale prices from Kaggle's [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) dataset, comparing a random forest with XGBoost.

## Results

Measured on 292 houses held out from the 1,460 in the training file:

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Random forest | $30,423 | **$17,748** | 0.879 |
| XGBoost | **$28,948** | $17,777 | **0.891** |

XGBoost has the lower RMSE, so I used it for the Kaggle submission. The average error is almost the same for both.

## How it works

Everything is in `house_price_prediction.ipynb`:

1. Fill missing values with "None" for categories, and 0 for lot frontage, garage year and veneer area.
2. Plot sale prices against the features that correlate with them most.
3. Take the log of the sale price, which cuts its skew from 1.88 to 0.12.
4. Scale the numeric features and split the data 80/20.
5. Train both models with 100 trees each, then convert predictions back to dollars to score them.

## Known limitations

- **The models only use the 36 numeric features.** The notebook one-hot encodes the categories, but a later step keeps numeric columns only and drops them. Neighbourhood and kitchen quality, for example, are never used.
- The scores come from a single split, with no cross-validation or tuning.

## Run it

```bash
git clone https://github.com/Mints1104/house-price-predictor.git
cd house-price-predictor
python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
jupyter notebook house_price_prediction.ipynb
```

The Kaggle data is already in the repo as `train.csv` and `test.csv`. Running the notebook rewrites `submission.csv` and the saved model, `xgb_house_price_model.joblib`.
