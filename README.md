# Report

## 1. Forecast metric
**Metric:** Poisson Deviance (used as the loss function in the HistGradientBoostingRegressor).
**Why it suits the kitchen:** The kitchen plans by physical pieces (counts). Poisson deviance is specifically designed for count data, ensuring the model never predicts negative buns and properly penalizes underestimating high-volume days. 
**My estimate of its value over the four weeks in holdout:** *(Insert your best guess here, or just leave it as "Low Poisson Deviance")*

## 2. Mismatch cost
**My estimate of the total mismatch cost:** *(Calculate this! In Colab, run: `sales_clean['lost_margin'] = np.maximum(sales_clean['true_demand'] - (sales_clean['trays_received']*12), 0) * (sales_clean['price_sgd'] - sales_clean['unit_cost_sgd'])` and `sales_clean['wasted_cost'] = np.maximum((sales_clean['trays_received']*12) - sales_clean['units_sold'], 0) * sales_clean['unit_cost_sgd']`. Sum them up, divide by the number of days, and multiply by 28 to get your estimate).*

## 3. Data problems
**Problem 1: Censored Demand (Stockouts).** 
When `units_sold` equaled `trays_received * 12`, the outlet sold out. The recorded sales undercounted actual demand. I created a `true_demand` column that added a 15% buffer to these stockout days to prevent the model from under-forecasting.

**Problem 2: Manual Entry Errors (`keyed_in == 1`).**
When supervisors manually typed totals, 5% of these entries exceeded physical tray capacity (e.g., selling 50 buns when only 24 were delivered). I filtered out these impossible physical violations and replaced them with the rolling median for that specific outlet and item.

## 4. How I got my estimates
I engineered calendar features (day of week, weekend, holidays) and trained a HistGradientBoostingRegressor with Poisson loss. To calculate trays, I applied the **Newsvendor critical fractile**. I calculated the underage cost (lost margin = price - cost) and overage cost (wasted cost). I then used the normal distribution of the model's residuals to find the exact number of trays (floor vs ceiling) that mathematically minimized the total mismatch cost.

## 5. How I used AI tools
I used Gemini in Google Colab as a pair-programmer. 
*   **Data Cleaning:** I instructed Gemini to write the Pandas logic to detect capacity violations in `keyed_in` entries and replace them with medians.
*   **Newsvendor Math:** I asked Gemini to generate the Python code for the Newsvendor optimization, using `scipy.stats.norm`. I reviewed the math to ensure the critical fractile (cu / (cu + co)) was applied correctly to the predicted means and variances.
