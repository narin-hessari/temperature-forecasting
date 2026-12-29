# Temperature Forecasting with Recurrent Networks

Forecasts daily minimum and maximum temperatures from Seattle weather records from 2012 through 2015. The project compares three recurrent architectures, tests outlier treatment and rolling forecast targets, and trains a separate model to classify weather conditions.

The best saved recurrent run on untreated data achieved **2.60 °C RMSE for daily lows** and **3.61 °C for daily highs**. The weather classifier reached **65% accuracy** across 288 evaluation examples.

## Experiments

- **Time series analysis.** Used autocorrelation plots to explore temperature patterns. Built sequences from precipitation, wind, and the daily temperature range, using a chronological 80/20 split.
- **Outlier treatment.** Compared the original observations with a version that replaces values more than three standard deviations from the mean.
- **Recurrent forecasting.** Trained GRU, LSTM, and simple RNN models in TensorFlow/Keras. Used Optuna to tune layer widths, dropout, learning rate, batch size, and input sequence length.
- **Rolling targets.** Tested GRU forecasts of temperatures averaged over 1, 4, 7, 10, and 14 days. Longer windows predict a smoother target, so this experiment is separate from the daily forecast comparison.
- **Weather classification.** Trained an LSTM to classify weather conditions from precipitation, wind, and minimum and maximum temperatures. Evaluated it with accuracy, F1 scores, and a confusion matrix.

## Results

Daily forecast errors from the saved notebook runs. Each cell shows **MAE / RMSE** in °C.

| Model | Low, untreated | High, untreated | Low, treated | High, treated |
| --- | ---: | ---: | ---: | ---: |
| GRU | — | — | **2.09 / 2.71** | **2.94 / 3.68** |
| LSTM | 2.27 / 2.76 | 2.99 / 3.83 | 2.29 / 2.92 | 3.17 / 4.02 |
| Simple RNN | **2.08 / 2.60** | **2.84 / 3.61** | 2.25 / 2.73 | 3.04 / 3.79 |

The GRU had the lowest errors in the outlier-treated runs. The untreated GRU notebook reports its final errors on a scaled target, so those values are omitted from the Celsius table. The untreated simple RNN run recorded a training and evaluation time of **13.37 seconds**.

![Observed and predicted daily low and high temperatures for the simple RNN](figures/rnn-observed-vs-predicted.png)

### Statistical baselines

The original project report also evaluated **ARIMA** and **seasonal ARIMA (SARIMA)**. In its untreated-data evaluation, SARIMA had the lowest reported MSE for both daily lows (**2.90 °C²**) and highs (**8.14 °C²**). These figures come from the report’s comparison, which is separate from the saved notebook runs above. This repository contains the recurrent model notebooks.

### Weather classification

The LSTM classifier recorded **65% accuracy**, **0.60 weighted F1**, and **0.34 macro F1**. The difference between the F1 scores reflects weaker performance on the less common weather classes.

![Confusion matrix for the LSTM weather classifier](figures/weather-confusion-matrix.png)

*Class IDs shown in the saved run: 0 is drizzle, 1 is fog, 2 is rain, and 4 is sun.*

## Run

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m jupyter notebook
```

Open [raw data](forecasting_raw_data.ipynb) or [outliers treated](forecasting_outliers_treated.ipynb). The bundled [Seattle weather CSV](seattle-weather.csv) is split chronologically into 1,168 training rows and 293 test rows.

The [weather classification appendix](weather_classification_course.ipynb) preserves two cells from the original outlier-treated notebook. It documents their original classifier state and legacy dependency requirements.

## Credits

University coursework, University of Alberta, 2024. The dataset is [Seattle weather from vega-datasets](https://github.com/vega/vega/blob/main/docs/data/seattle-weather.csv).
