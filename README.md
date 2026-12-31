# Electricity procurement in Colombia
### Estimating the weighted average price of a product when a tender opens

**Santiago Escárraga Vallejo** · [Analysis notebook in Spanish](precios_energia.ipynb) · [Test predictions](predicciones.csv) · [Streamlit app](app.py)

This project grew out of a 2025 research pilot by the GCPDS team at Universidad Nacional de Colombia, Manizales, with CHEC. The team explored electricity purchasing through SICEP tenders. I adapted the experiments for a public portfolio using a synthetic dataset and a revised time-based evaluation.

**Every price, date, contract and performance figure shown here is simulated.** The repository contains no internal records, company models or Drive dependencies.

## What could we know at publication?

A tender can include several products with different delivery periods. In the simulation, 82% of notices contain more than one product. Shifting a spreadsheet by one row could give a model the eventual price of a sibling product before the award was announced.

I grouped historical product prices by closing date. Each new notice receives the three latest averages that were available strictly before publication. The simplest forecast uses the most recent one. Historical information updates as awards become available, while the trained models stay fixed during testing.

![Synthetic product prices and the latest available reference during training](historico.png)

## Results

I compared seven regressors across four expanding validation windows. The latest closing price was the strongest reference, with a mean absolute error of 10.91 COP/kWh. Lasso came closest at 11.09 and beat the reference in two of four windows.

| Model | Test MAE (COP/kWh) | Test RMSE (COP/kWh) | Test R² |
|---|---:|---:|---:|
| Latest closing date | 12.02 | 14.69 | −0.257 |
| Lasso | 9.13 | 11.19 | 0.271 |
| TabNet | 14.44 | 18.85 | −1.071 |

Lasso reduced MAE by 24% on the final 182 products. Its lead varied over time. The simulated market B showed a mean signed error of −2.98 COP/kWh, suggesting a tendency to underpredict. The generator contains linear effects by design. These results cannot establish performance or savings for CHEC.

![Lasso predictions against simulated prices and residuals by publication date](evaluacion.png)

## Inside the notebook

1. **Business question.** Define the product-level target and distinguish it from choosing an optimal reserve price.
2. **Data quality.** Join 320 tenders to 978 products, check identifiers and inspect missing values.
3. **Preparation.** Exclude 26 products without enough history and 23 awaiting closure at the cutoff. Use 747 training products. Check that changes to future prices leave earlier features unchanged. Inspect distributions and [rank correlations](correlaciones.png).
4. **Regression.** Fit Lasso, Elastic Net, SVR, Random Forest, Gradient Boosting, XGBoost and CatBoost. Fit imputation and scaling separately in each window.
5. **Interpretation.** Compare errors by contract duration and market. Check that SHAP contributions reconstruct the predicted prices.
6. **TabNet and Optuna.** Run eight trials with four temporal folds each, select the training duration from validation and inspect [attention masks](mascaras.png).
7. **Evaluation.** Compare all three finalists on identical products and export the records used by the dashboard.

![Mean absolute SHAP contributions for Lasso in COP per kWh](shap.png)

## Run locally

Use Python 3.12 in a virtual environment and run these commands from the project folder. The dashboard reads the included synthetic CSV. It works independently of model training.

```bash
python -m pip install -r dashboard.txt
python -m streamlit run app.py
```

To train the models, install the analysis dependencies and open the notebook. The PyTorch CPU build is sufficient. On macOS, use the standard torch package. On Google Colab, open the notebook and follow its first setup cell.

```bash
python -m pip install -r requirements.txt
python -m jupyter lab precios_energia.ipynb
```

Run the cells in order. The notebook generates the two input tables, figures and test CSV locally. The recorded run used seed 42 and CPU training. Library versions and hardware may affect optimization and floating-point results.

## Credits

This is a personal portfolio adaptation of collaborative GCPDS–UNAL and CHEC research. It preserves the product-level question, regression comparisons and TabNet experiments. The simulation, historical joins, validation checks and dashboard belong to this edition.
