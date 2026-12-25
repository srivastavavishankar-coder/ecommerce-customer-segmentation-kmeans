# E-Commerce Customer Segmentation (RFM & K-Means Clustering)

An end-to-end unsupervised machine learning project analyzing **541,909 UK online retail transactions** using **Python (Pandas, Scikit-learn, Yellowbrick, Matplotlib, Seaborn)**. This notebook cleans raw invoice logs, builds customer-level behavioral metrics, and uses **K-Means clustering** to group shoppers into distinct segments for targeted marketing and retention.

## Core Questions Explored
1. **Customer Behavior:** How do online shoppers differ in terms of total spend (`Sales`), transaction volume (`InvoiceNo`), and time since purchase (`Last Transaction`)?
2. **Feature Relationships:** Does higher purchase frequency actually translate into higher total spend across regular customers?
3. **Optimal Grouping:** How many distinct customer segments naturally exist in the data once extreme wholesale outliers are removed?
4. **Actionable Segments:** Which customer groups drive the bulk of revenue, and how should marketing or retention strategies differ for each?

## Dataset Structure
The raw transaction file (`data.csv`) covers online retail orders from **December 2010 to December 2011** across 8 columns:

| Column | Description |
| :--- | :--- |
| `InvoiceNo` | Unique invoice number (prefix `C` indicates cancelled orders) |
| `StockCode` | Unique product/item code |
| `Description` | Product name |
| `Quantity` | Units purchased per transaction (negative values indicate returns) |
| `InvoiceDate` | Date and timestamp of the order |
| `UnitPrice` | Price per unit (in GBP) |
| `CustomerID` | Unique customer identifier |
| `Country` | Customer's country |

## Data Cleaning & Feature Engineering
Raw transaction data couldn't be fed straight into K-Means, so the notebook runs through four preparation steps first:
* **Dropped Missing & Invalid Records:** Removed rows with missing `CustomerID` (~135K guest entries) and filtered out negative `Quantity` rows (returns and cancellations), bringing the dataset to **397,924 valid transactions**.
* **Built Customer-Level Features:** Created a `Sales` column (`Quantity * UnitPrice`) and aggregated the data by `CustomerID` into three behavioral metrics—total `Sales`, transaction count (`InvoiceNo`), and days elapsed (`Last Transaction`)—producing **4,347 customer-country profiles**.
* **Removed Extreme Outliers:** Used the **IQR method** (`1.5 * IQR`) on `Sales` to filter out bulk/wholesale buyers that would distort cluster centers, leaving **3,923 core customers**.
* **Normalized Features:** Scaled `Last Transaction`, `InvoiceNo`, and `Sales` to a `0–1` range using `MinMaxScaler` so high-magnitude spend values wouldn't overpower frequency or time metrics.

## Key Findings
* **Frequency Drives Spend:** Transaction count (`InvoiceNo`) has a strong positive correlation with total `Sales` (**r = 0.63**), while `Last Transaction` shows a moderate correlation with `Sales` (**r = 0.31**).
* **3 Clear Customer Segments:** Testing $k = 1$ to $10$ with Yellowbrick's **Elbow Visualizer** pointed cleanly to **`k = 3`** (Distortion Score = **173.237**).
* **Strong Cluster Separation:** The final 3-cluster K-Means model achieved a **Silhouette Score of 0.774**, showing well-defined groups with minimal overlap.
* **Segment Breakdown (Normalized Centroids):**
  * **Cluster 0 — Newer / Low-Spend Shoppers** (`Last Transaction: 0.22`, `InvoiceNo: 0.04`, `Sales: 0.15`): Recent or newer buyers with low order volume and modest spend.
  * **Cluster 1 — Older / Low-Engagement Shoppers** (`Last Transaction: 0.78`, `InvoiceNo: 0.04`, `Sales: 0.16`): Longer-standing accounts with low purchase frequency and low total spend.
  * **Cluster 2 — High-Value Core Customers** (`Last Transaction: 0.80`, `InvoiceNo: 0.16`, `Sales: 0.63`): The highest-spending, most active buyers who generate the majority of core revenue.

## Recommended Actions
1. **Protect Cluster 2 (High-Value Core):** Prioritize this group for VIP perks, early access to new stock, and loyalty rewards rather than heavy discounting.
2. **Convert Cluster 0 (Newer / Low-Spend):** Send automated follow-up recommendations and bundle offers after their first few purchases to build repeat buying habits.
3. **Re-Engage Cluster 1 (Low-Engagement) Selectively:** Use low-cost email campaigns or seasonal win-back discounts instead of spending paid ad budget on low-return accounts.

## Tools & Libraries
* **Python:** `pandas`, `numpy` (data cleaning, groupby aggregations, IQR outlier filtering)
* **Machine Learning:** `scikit-learn` (`MinMaxScaler`, `KMeans`, `silhouette_score`)
* **Evaluation & Visualization:** `yellowbrick` (`KElbowVisualizer`), `matplotlib`, `seaborn`


