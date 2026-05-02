# Stock Price Correlation Coefficient Prediction

This project focuses on predicting stock price correlation coefficients using financial time series data from S&P 500 companies. The goal is to model the dynamic relationship between asset prices and forecast future correlation values using a hybrid ARIMA-LSTM approach.

Financial correlations are important in portfolio construction, risk management, and market analysis, but they often change unpredictably during volatile market conditions. This project explores how traditional statistical models and deep learning models can be combined to improve correlation forecasting.

---

## Project Overview

The project analyzes historical S&P 500 stock data and computes rolling correlation coefficients between selected stock pairs. These rolling correlation sequences are then used as inputs for time series prediction.

The modeling pipeline uses two stages:

1. **ARIMA Model**
   - Captures the linear structure in the correlation time series.
   - Produces in-sample predictions and residuals.
   - Generates a baseline forecast for the next correlation value.

2. **LSTM Model**
   - Learns nonlinear patterns from the ARIMA residuals.
   - Predicts the residual correction for the next time step.
   - Improves the final forecast by modeling patterns that ARIMA alone cannot capture.

The final hybrid prediction is created by combining the ARIMA forecast with the LSTM-predicted residual.

---

## Dataset

The project uses historical S&P 500 stock data from 2008 to 2017.

The included data files are:

```text
SP500_list.csv
SP500_index.csv
stock08_price.csv
```

### Data Description

- `SP500_list.csv`  
  Contains the list of S&P 500 companies and sector information.

- `SP500_index.csv`  
  Contains S&P 500 index values over time.

- `stock08_price.csv`  
  Contains cleaned and preprocessed stock price data used for correlation modeling.

Rolling window correlations were computed between selected stock pairs using a 100-day window and 100-day stride. Each sample consists of a 20-step correlation sequence used to predict the 21st-step correlation value.

---

## Project Workflow

The overall project workflow is:

1. Load S&P 500 stock price data.
2. Perform exploratory data analysis.
3. Analyze sector distribution and index behavior.
4. Compute rolling correlation coefficients between stock pairs.
5. Prepare train, development, and test sequences.
6. Fit ARIMA models to capture linear trends.
7. Extract ARIMA residuals.
8. Train an LSTM model on residual sequences.
9. Combine ARIMA forecasts with LSTM residual corrections.
10. Evaluate and compare model outputs.

---

## Notebooks

The project includes the following notebooks:

```text
EDA.ipynb
ARIMA_1.ipynb
LSTM_1.ipynb
Model-Comparison.ipynb
```

### `EDA.ipynb`

Performs exploratory data analysis on S&P 500 company and stock price data.

Main analysis includes:

- Distribution of S&P 500 companies by GICS sector.
- Number of sub-industries per sector.
- Stock price trends over time.
- S&P 500 index close price movement.
- Feature distribution analysis.
- Correlation matrix of stock variables.

### `ARIMA_1.ipynb`

Implements ARIMA-based time series modeling.

Main tasks include:

- Fitting ARIMA models to 20-step rolling correlation sequences.
- Testing multiple ARIMA orders.
- Comparing models using RMSE and AIC.
- Selecting ARIMA(1,0,1) as the main model.
- Extracting residuals for downstream LSTM modeling.
- Producing ARIMA forecasts for the 21st time step.

### `LSTM_1.ipynb`

Implements the LSTM residual prediction model.

Main tasks include:

- Loading ARIMA residual sequences.
- Training an LSTM model to predict the next-step residual.
- Using early stopping to prevent overfitting.
- Tracking training and validation loss.
- Saving the trained LSTM model.

### `Model-Comparison.ipynb`

Compares model outputs and demonstrates the hybrid prediction process.

---

## Methodology

### ARIMA Model

ARIMA, or AutoRegressive Integrated Moving Average, is used to model the linear component of the correlation time series.

The project tested multiple ARIMA configurations, including:

```text
ARIMA(1,0,1)
ARIMA(2,1,2)
ARIMA(0,1,1)
ARIMA(1,1,1)
ARIMA(3,1,0)
ARIMA(2,0,2)
```

Based on the project report, ARIMA(1,0,1) achieved the lowest RMSE of approximately 0.3147 among the evaluated models. Although ARIMA(3,1,0) produced a lower AIC, ARIMA(1,0,1) was selected because it provided the best in-sample predictive accuracy while keeping model complexity low.

---

### LSTM Model

The LSTM model is used to learn nonlinear patterns that remain in the ARIMA residuals.

The LSTM architecture consists of:

```text
LSTM layer with 32 units
Dense output layer with 1 unit
Optimizer: Adam
Loss: Mean Squared Error
Early stopping based on validation loss
```

The model takes a 20-step residual sequence as input and predicts the residual correction for the 21st time step.

---

### Hybrid ARIMA-LSTM Model

The hybrid model combines both components:

```text
Final Prediction = ARIMA Forecast + LSTM Predicted Residual
```

The ARIMA model first predicts the next correlation value based on linear time series structure. The LSTM then predicts the nonlinear residual correction. The final forecast is clipped to the valid correlation range of -1 to 1.

Example from the project report:

```text
ARIMA forecast: -0.1319
LSTM residual correction: -0.1072
Final hybrid predicted correlation: -0.2391
```

This approach allows the model to capture both linear and nonlinear dynamics in financial correlation data.

---

## Key Insights

The exploratory analysis showed that:

- The S&P 500 has a diverse sector composition, with strong representation from consumer and technology sectors.
- Stock prices showed notable volatility around the 2008-2009 financial crisis.
- The S&P 500 index showed a sharp decline during the crisis followed by a strong recovery after 2009.
- Open, high, low, and close prices are highly correlated.
- Volume has weaker correlation with price variables but stronger correlation with adjusted volume.
- Feature distributions and correlation matrices helped guide preprocessing and model design.

The modeling results showed that:

- ARIMA is useful for capturing linear structure in correlation sequences.
- ARIMA residuals still contained temporal patterns, meaning the residuals were not pure white noise.
- LSTM was able to learn nonlinear patterns from the residuals.
- Combining ARIMA and LSTM produced a more flexible and robust forecasting framework.

---

## Project Structure

```text
Stock-Price-Prediction/
│
├── README.md
├── EDA.ipynb
├── ARIMA_1.ipynb
├── LSTM_1.ipynb
├── Model-Comparison.ipynb
│
├── SP500_list.csv
├── SP500_index.csv
├── stock08_price.csv
│
└── models/
    └── hybrid_LSTM/
        └── custom_lstm.h5
```

Note: Some trained model folders were not included in this repository because they were larger than GitHub's 100 MB file size limit.

---

## Requirements

The project uses Python and the following main libraries:

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
statsmodels
pmdarima
tensorflow
keras
jupyter
```

Install dependencies using:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels pmdarima tensorflow keras jupyter
```

If a `requirements.txt` file is added later, dependencies can be installed using:

```bash
pip install -r requirements.txt
```

---

## How to Run

1. Clone the repository.

```bash
git clone https://github.com/varun11i/Stock-Price-Prediction.git
cd Stock-Price-Prediction
```

2. Install the required packages.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels pmdarima tensorflow keras jupyter
```

3. Open Jupyter Notebook.

```bash
jupyter notebook
```

4. Run the notebooks in the following order:

```text
EDA.ipynb
ARIMA_1.ipynb
LSTM_1.ipynb
Model-Comparison.ipynb
```

---

## Model Files

The full model folders were not included because some files exceeded GitHub's 100 MB upload limit.

The repository includes the smaller trained LSTM model file:

```text
models/hybrid_LSTM/custom_lstm.h5
```

Large model checkpoints or generated model outputs should be stored externally using Google Drive, GitHub Releases, or Git LFS if needed.

---

## Limitations

- Financial correlation data is noisy and can change quickly during market shocks.
- The rolling correlation sequences are relatively short, which limits the complexity of models that can be reliably trained.
- ARIMA captures linear patterns but cannot fully model nonlinear market behavior.
- LSTM can capture nonlinear temporal structure but requires careful tuning and enough training data.
- The current implementation treats ARIMA and LSTM as separate modules rather than a fully automated end-to-end pipeline.
- Some large model files are excluded from the repository due to GitHub file size limits.

---

## Future Work

Future improvements may include:

- Building an end-to-end ARIMA-LSTM framework.
- Automating residual transfer between ARIMA and LSTM.
- Testing additional stock pairs and longer time windows.
- Comparing against other forecasting models such as GRU, Transformer-based models, and XGBoost.
- Adding walk-forward validation for more realistic financial forecasting.
- Improving model tuning and hyperparameter search.
- Storing large model files using Git LFS or external cloud storage.

---