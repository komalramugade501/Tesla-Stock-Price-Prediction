# Tesla Stock Price Prediction

Machine learning project that predicts Tesla's next closing price from the previous 60 closing prices, comparing Linear Regression and Random Forest Regression. Includes a Streamlit app. Built as a Machine Learning Internship minor project.

## Dataset
- Source: Historical TSLA daily price CSV (columns: Date, Open, High, Low, Close, Adj Close, Volume); original download source not recorded
- 2,843 daily rows, 7 columns, 2010-07-01 to 2021-10-14
- Target: next-day closing price

## Approach
1. Sort data by date and select the Close price
2. Scale with MinMaxScaler, fitted on the training period only (no test data leakage)
3. Build 60-day sliding windows as features
4. Chronological 80/20 split: 2,226 training samples, 557 test samples (test starts 2019-08-01)
5. Train Linear Regression and Random Forest (100 trees)
6. Evaluate with MAE, RMSE and R2 on the original price scale
7. Compare against a naive baseline (tomorrow = today)

## Results (test period: Aug 2019 to Oct 2021)

| Model | MAE | RMSE | R2 |
|---|---|---|---|
| Linear Regression | 11.24 | 17.66 | 0.9959 |
| Random Forest | 323.31 | 422.62 | -1.3356 |
| Naive baseline (tomorrow = today) | 10.84 | 17.22 | n/a |

## Limitations
- Random Forest cannot predict outside its training range. Training prices peaked at $77 while test prices reached $883, so its predictions stayed near $75.
- Linear Regression did not beat the naive baseline. A high R2 on a trending price series can be misleading.
- The dataset ends on 14 Oct 2021, so the app's "next price" is for the day after that date, not today.
- Educational project. Not financial advice.

## Future Improvements
- Predict daily returns (price change) instead of raw price
- Walk-forward validation and extra features (volume, moving averages)

## How to Run

    pip install -r requirements.txt
    python stock_prediction.py
    streamlit run app.py

## Project Structure

    data/tesla_stock.csv      dataset
    results/                  saved model, scaler, metrics, graphs
    stock_prediction.py       training and evaluation
    app.py                    Streamlit app

## Tech Stack
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Streamlit, Joblib
