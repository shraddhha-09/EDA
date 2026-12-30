# Mall Customer Segmentation Using K-Means Clustering

A complete, beginner-friendly Data Science project exploring customer demographics and spending habits at a shopping mall, applying unsupervised machine learning (**K-Means Clustering**) to segment customers into actionable marketing groups.

---

## 📌 Project Overview
Shopping malls welcome a diverse range of customers with distinct financial capacities and purchasing habits. Treating all customers the same leads to inefficient marketing. 

In this project, we analyze customer records from `Mall_Customers.csv` based on **Age**, **Annual Income**, and **Spending Score**. We follow the entire data science lifecycle—from exploratory data analysis and data visualization to feature scaling, finding the optimal number of clusters using the **Elbow Method**, training a **K-Means Clustering** model, and interpreting each customer segment for business decision-making.

---

## 📁 Repository Structure
```text
mall_cust_segmentation/
├── Mall_Customers.csv              # Original dataset (200 customer records)
├── Mall_Customer_Segmentation.ipynb # Complete Jupyter Notebook with code, markdown, and embedded outputs
├── generate_nb.py                  # Script used to generate and automate notebook execution
└── README.md                       # Project documentation and summary
```

---

## 📊 Dataset Details
- **Dataset File:** `Mall_Customers.csv`
- **Total Records:** 200 customers
- **Features:**
  1. `CustomerID`: Unique numerical identifier for each customer (removed prior to clustering).
  2. `Genre` / `Gender`: Gender of the customer (`Female`: 56%, `Male`: 44%).
  3. `Age`: Customer age in years (Range: 18 to 70 years, Mean: 38.85 years).
  4. `Annual Income (k$)`: Customer annual earnings in thousands of dollars (Range: $15k to $137k, Mean: $60.56k).
  5. `Spending Score (1-100)`: Behavioral score assigned by the mall based on purchase frequency and amount (Range: 1 to 99, Mean: 50.20).

---

## 🔍 Project Methodology & Sections

### Section 1: Project Introduction
Introduction to customer segmentation, problem statement, project objectives, and why unsupervised learning is suited for grouping unlabeled customer data.

### Section 2: Import Libraries
Imports core data science libraries:
- `pandas`: Data manipulation and tabular analysis.
- `numpy`: Numerical computing and vectorized operations.
- `matplotlib.pyplot` & `seaborn`: Data visualization and thematic styling.
- `scikit-learn` (`StandardScaler`, `KMeans`): Standardizing feature scales and clustering.
- `IPython.display`: Rendering bordered comparison tables.

### Section 3: Load Dataset
Loads `Mall_Customers.csv`, previews the first 5 (`head()`) and last 5 (`tail()`) rows, inspects data types (`info()`), dimensions (`shape`), and statistical distributions (`describe()`).

### Section 4: Data Cleaning
- Checked for missing values (`df.isnull().sum()`) $\rightarrow$ **0 missing values**.
- Checked for duplicate entries (`df.duplicated().sum()`) $\rightarrow$ **0 duplicates**.
- Renamed `Genre` to `Gender` for clarity.
- Dropped `CustomerID` from the clustering feature set to prevent arbitrary database indexes from skewing geometric distances.

### Section 5: Exploratory Data Analysis (EDA)
- Analyzed gender proportions: 112 females (56%) and 88 males (44%).
- Analyzed age spread: median age of 36 years, peak concentration between 25 and 35.
- Analyzed income spread: median income of $61.5k, ranging up to $137k.
- Analyzed spending score spread: balanced distribution across 1 to 99.
- Analyzed gender vs. spending score: female average score (51.5) vs. male average score (48.5).

### Section 6: Data Visualization
Generated 7 visual figures:
1. Gender count bar chart with count labels.
2. Age distribution histogram with KDE.
3. Annual Income distribution histogram with KDE.
4. Spending Score distribution histogram with KDE.
5. Annual Income vs. Spending Score scatter plot (unveiling 5 visible clusters).
6. Age vs. Spending Score scatter plot (showing higher spending among younger shoppers).
7. Feature correlation heatmap (highlighting weak linear correlation between income and spending score, demonstrating the need for non-linear clustering).

### Section 7: Understanding K-Means Clustering
Explains unsupervised learning, cluster centroids, Euclidean distance, and why distance-based algorithms require feature scaling.

### Section 8: Data Preparation
Selected `Annual Income (k$)` and `Spending Score (1-100)` as the primary behavioral clustering features. Applied Scikit-Learn's `StandardScaler` so both features have $\mu = 0$ and $\sigma = 1$.

### Section 9: Finding the Number of Clusters (The Elbow Method)
Computed Within-Cluster Sum of Squares (WCSS / Inertia) for $K = 1$ to $10$. Plotted the elbow curve, identifying a sharp elbow point at **$K = 5$** (where WCSS reduction levels off from 65.57 to 60.13).

### Section 10: Apply K-Means Clustering
- Trained `KMeans(n_clusters=5, init='k-means++', random_state=42)`.
- Assigned cluster labels (0 to 4) back to the dataset.
- Inversely transformed cluster centroids back to original dollar and score values.
- Plotted the 5 clusters with distinct colors and prominent centroid markers.

### Section 11: Understanding Customer Groups & Comparison Table
Calculated group statistics, assigned empirical names based on observed data, and generated a bordered comparison table.

### Section 12: Final Conclusion
Summarized findings, algorithm learnings, mall business applications, project limitations, and next steps.

---

## 📋 Customer Segments Comparison Table

The table below provides a comprehensive comparison across all 5 identified customer segments:

| Cluster | Segment Name | Customer Count | Share (%) | Avg Age | Avg Annual Income | Avg Spending Score | Customer Behavioral Profile | Tailored Mall Business Strategy |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **0** | **Middle-Income Balanced Spenders** | 81 | 40.5% | 42.7 yrs | $55.30k | 49.52 | Moderate earnings with prudent, balanced spending habits. | Maintain engagement with seasonal sales, family promos, and loyalty points. |
| **1** | **High-Income High Spenders (VIPs)** | 39 | 19.5% | 32.7 yrs | $86.54k | 82.13 | Affluent, younger shoppers with high appetite for premium retail. | Provide premium concierge, luxury brand events, and exclusive VIP loyalty rewards. |
| **2** | **Low-Income High Spenders (Carefree)** | 22 | 11.0% | 25.3 yrs | $25.73k | 79.36 | Younger shoppers and students spending enthusiastically despite lower earnings. | Offer trendy fast-fashion, student discounts, and social media promotions. |
| **3** | **High-Income Low Spenders (Savers)** | 35 | 17.5% | 41.1 yrs | $88.20k | 17.11 | High-earning individuals who visit infrequently or buy conservatively. | Send high-value proposition ads, quality guarantees, and luxury durable goods. |
| **4** | **Low-Income Low Spenders (Budget-Conscious)** | 23 | 11.5% | 45.2 yrs | $26.30k | 20.91 | Cautious shoppers with limited disposable income. | Provide budget-friendly essentials, clearance discounts, and cashback deals. |

---

## 💡 Key Business Takeaways
1. **Income Does Not Dictate Spending:** High income does not guarantee high spending (Cluster 3 earns $88k but spends score 17). Conversely, low income does not prevent high spending (Cluster 2 earns $25k but spends score 79).
2. **VIP Focus (Cluster 1):** Almost 20% of the customer base represents high-earning, high-spending VIPs. They are the most lucrative segment for luxury boutiques and premium dining.
3. **The Core Majority (Cluster 0):** Over 40% of customers belong to the balanced middle group. Consistent loyalty perks and community events will preserve this stable revenue stream.
4. **Youth-Oriented Marketing (Cluster 2):** Customers under 30 exhibit the highest spending tendencies relative to their income. Social media marketing, trendy food options, and modern apparel appeal strongly to them.

---

## 🛠️ How to Run This Project
1. **Clone or Navigate to the Directory:**
   ```bash
   cd /home/omkar/Desktop/EDA2/mall_cust_segmentation
   ```
2. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook Mall_Customer_Segmentation.ipynb
   ```
3. **Execute All Cells:**
   In Jupyter's menu, select `Kernel -> Restart & Run All`. All 44 cells will execute cleanly from top to bottom, displaying all statistical tables and charts.

---

*Project developed with Python, Pandas, Matplotlib, Seaborn, and Scikit-Learn.*
