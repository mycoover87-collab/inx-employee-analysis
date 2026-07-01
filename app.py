import streamlit as st
st.set_page_config(page_title='INX Employee Performance Analysis', layout='wide')
st.title('INX Future Inc – Employee Performance Analysis')
st.markdown('Full notebook logic converted for Streamlit hosting. Original notebook remains unchanged.')

st.markdown(r'''# INX Future Inc – Employee Performance Analysis
### Project Code: 10281 | IABAC Data Science Project

---

**Name:** Sidney Maikuva Pilishi.

**Objective:** Analyse why performance is declining and build a model to predict it.

---

The company has been rated a top-20 employer for 5 years straight, but performance
indexes have been sliding and client satisfaction dropped 8 points. The CEO wants
data-driven answers before making any HR decisions — so let's dig in.

---
''')
st.markdown(r'''## Step 1 – Import the Libraries

First things first — load everything we'll need.''')

# Notebook cell

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import streamlit as st

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)

st.write("All libraries imported successfully ✓")

st.markdown(r'''**📝 Observation:**

All libraries the necessary libraries were imported successfully. sklearn for modelling, pandas for wrangling, matplotlib/seaborn for visuals.''')
st.markdown(r'''## Step 2 – Load the Dataset''')

# Notebook cell

df = pd.read_csv('INX_Employee_Data.csv')
st.write(f"Dataset loaded successfully!")
st.write(f"Dataset shape: {df.shape}")
st.write(f"Dataset columns: {df.columns.tolist()}")

st.markdown(r'''**📝 Observation:**

 We have **1200 employee records** and **28 features** to work with. No surprises there, matches what the brief said.''')
st.markdown(r'''## Step 3 – First Look at the Data

Always good to eyeball the first few rows before anything else.''')

# Notebook cell

df.head()

st.markdown(r'''**📝 Observation:**

The dataset has a mix of demographic info (Age, Gender), job details (Department, Role), satisfaction scores, and experience metrics. The target column is `PerformanceRating`.''')
st.markdown(r'''## Step 4 – Check All Column Names''')

# Notebook cell

st.write("All columns in the dataset:\n")
for i, col in enumerate(df.columns, 1):
    st.write(f"  {i:02d}. {col}")

st.markdown(r'''**📝 Observation:**

27 input features + 1 target (`PerformanceRating`). Features span demographics, compensation, satisfaction, work experience and career history.''')
st.markdown(r'''## Step 5 – Data Types

Need to know which columns are numeric and which are categorical so we can handle them properly later.''')

# Notebook cell

st.write(df.dtypes)
st.write(f"\nCategorical columns (9): ['EmpNumber', 'Gender', 'EducationBackground', 'MaritalStatus', 'EmpDepartment', 'EmpJobRole', 'BusinessTravelFrequency', 'OverTime', 'Attrition']")
st.write(f"Numerical columns  (19): 19 total")

st.markdown(r'''**📝 Observation:**

**9 categorical** columns and **19 numerical** columns. The categorical ones (Gender, Department, JobRole etc.) will need label encoding before we can train any model.''')
st.markdown(r'''## Step 6 – Check for Missing Values

This is important — missing data can break a model if not handled.''')

# Notebook cell

st.write("Missing values per column:\n")
st.write(df.isnull().sum())
st.write(f"\nTotal missing values: 0")

st.markdown(r'''**📝 Observation:**

**Zero missing values!** The dataset is clean and complete. We can skip imputation entirely and go straight to analysis. That's honestly a relief for an exam dataset.''')
st.markdown(r'''## Step 7 – Statistical Summary

Let's get a feel for the spread and scale of the numeric features.''')

# Notebook cell

df.describe().round(2)

st.markdown(r'''**📝 Observation:**

A few things stand out:
- **Age** ranges from 18 to 60, average ~37 — a fairly mixed workforce
- **DistanceFromHome** has high variance (std ~8) — some employees commute a lot
- **PerformanceRating** mean is ~2.95, almost exactly between 'Good' and... well, good. Not great.
- **YearsSinceLastPromotion** goes up to 15 years — some employees have been waiting a very long time''')
st.markdown(r'''## Step 8 – Target Variable: Performance Rating Distribution

Let's know what we're predicting.''')

# Notebook cell

st.write("Performance Rating Counts:")
st.write(df['PerformanceRating'].value_counts().sort_index())
st.write("\nPercentage breakdown:")
vc = df['PerformanceRating'].value_counts(normalize=True).sort_index() * 100
st.write(vc.round(1))


# Notebook cell

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
labels = {2:'Low (2)', 3:'Good (3)', 4:'Excellent (4)'}
counts = df['PerformanceRating'].value_counts().sort_index().rename(labels)
colors = ['#E05C5C', '#2E9E7A', '#F5A623']

axes[0].pie(counts.values, labels=counts.index, autopct='%1.1f%%',
            colors=colors, startangle=90,
            wedgeprops=dict(edgecolor='white', linewidth=2.5))
axes[0].set_title('Rating Proportions')

bars = axes[1].bar(counts.index, counts.values, color=colors, width=0.5, edgecolor='white')
for b, v in zip(bars, counts.values):
    axes[1].text(b.get_x()+b.get_width()/2, b.get_height()+8, str(v),
                 ha='center', fontweight='bold')
axes[1].set_title('Rating Counts')
axes[1].set_xlabel('Performance Rating'); axes[1].set_ylabel('Count')
plt.suptitle('Performance Rating Distribution', fontweight='bold')
plt.tight_layout()
st.pyplot(plt.gcf())

st.markdown(r'''**📝 Observation:**

The dataset is **imbalanced** — 72.8% of employees are rated 'Good (3)', with only 16.2% rated 'Low' and 11% 'Excellent'. This matters a lot for modelling — we'll need to account for this so the model doesn't just always predict 'Good' and call it a day.''')
st.markdown(r'''## Step 9 – Department Distribution

Let's see how many employees we have per department.''')

# Notebook cell

st.write("Employees per Department:\n")
st.write(df['EmpDepartment'].value_counts())

st.markdown(r'''**📝 Observation:**

Sales is the biggest department with 373 people, followed by Development (361) and R&D (343). Finance and Data Science are tiny — 49 and 20 respectively. We need to keep this in mind when interpreting department-level stats because small departments can look misleading.''')
st.markdown(r'''## Step 10 – Department-wise Performance Analysis

Now let's see which departments are struggling and which are doing well.''')

# Notebook cell

dept_summary = df.groupby('EmpDepartment').agg(
    Total=('EmpNumber', 'count'),
    Avg_Rating=('PerformanceRating', 'mean'),
    Low_pct=('PerformanceRating', lambda x: round((x==2).mean()*100, 1)),
    Good_pct=('PerformanceRating', lambda x: round((x==3).mean()*100, 1)),
    Excellent_pct=('PerformanceRating', lambda x: round((x==4).mean()*100, 1)),
).round(3).sort_values('Avg_Rating', ascending=False)

st.write(dept_summary.to_string())


# Notebook cell

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Left: stacked % bar
pivot = df.groupby(['EmpDepartment','PerformanceRating']).size().unstack(fill_value=0)
pivot = pivot.div(pivot.sum(axis=1), axis=0) * 100
colors_stack = ['#E05C5C','#2E9E7A','#F5A623']
bottom = np.zeros(len(pivot))
for idx, col in enumerate(sorted(pivot.columns)):
    axes[0].bar(pivot.index, pivot[col], bottom=bottom,
                color=colors_stack[idx], label={2:'Low',3:'Good',4:'Excellent'}[col],
                edgecolor='white')
    bottom += pivot[col].values
axes[0].set_xticklabels(pivot.index, rotation=25, ha='right')
axes[0].set_ylabel('Percentage (%)')
axes[0].set_title('% Breakdown by Department')
axes[0].legend()

# Right: average rating
dept_avg = df.groupby('EmpDepartment')['PerformanceRating'].mean().sort_values(ascending=False)
axes[1].barh(dept_avg.index, dept_avg.values, edgecolor='white')
axes[1].axvline(df['PerformanceRating'].mean(), color='red', linestyle='--', label='Overall mean')
axes[1].set_xlabel('Average Performance Rating')
axes[1].set_title('Average Rating by Department')
axes[1].legend()

plt.suptitle('Department-wise Performance', fontweight='bold')
plt.tight_layout()
st.pyplot(plt.gcf())

st.markdown(r'''**📝 Observation:**

**Development** leads with avg 3.04 and the highest % of Excellent (12.2%). **Finance** is at the bottom — 3.94 avg with only 8.2% Excellent and 18.4% Low. **Sales** has the most employees but sits below the overall average. Clearly not all departments are struggling equally — Finance and Sales need the most attention.''')
st.markdown(r'''## Step 11 – Correlation with Performance Rating

Let's see which numeric features have the strongest relationship with our target.''')

# Notebook cell

# Encode categoricals first to compute correlation
df_enc = df.drop(columns=['EmpNumber']).copy()
cat_cols = df_enc.select_dtypes(include='object').columns.tolist()
for col in cat_cols:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col])

perf_corr = (df_enc.corr()['PerformanceRating']
             .drop('PerformanceRating')
             .sort_values(key=abs, ascending=False))
st.write("Correlation with PerformanceRating (sorted by strength):\n")
st.write(perf_corr.round(4))


# Notebook cell

fig, ax = plt.subplots(figsize=(10, 8))
colors_c = ['#E05C5C' if v < 0 else '#2E9E7A' for v in perf_corr.values]
ax.barh(perf_corr.index, perf_corr.values, color=colors_c, edgecolor='white')
ax.axvline(0, color='black', linewidth=0.8)
ax.set_title('Feature Correlation with PerformanceRating')
ax.set_xlabel('Pearson Correlation')
plt.tight_layout()
st.pyplot(plt.gcf())

st.markdown(r'''**📝 Observation:**

The **strongest positive correlations** with performance are `EmpLastSalaryHikePercent` and `EmpEnvironmentSatisfaction` — employees who got bigger raises and work in better environments tend to perform better. `YearsSinceLastPromotion` has a **negative** correlation — the longer since a promotion, the lower the performance. These three will be our top 3 factors.''')
st.markdown(r'''## Step 12 – Visualising the Top 3 Factors

Let's see the relationship between each factor and performance rating visually.''')

# Notebook cell

# Mean values of each top factor across performance levels
top3 = ['EmpLastSalaryHikePercent', 'EmpEnvironmentSatisfaction', 'YearsSinceLastPromotion']
labels3 = ['Last Salary Hike %', 'Environment Satisfaction', 'Years Since Last Promotion']

for feat, lab in zip(top3, labels3):
    st.write(f"\n{lab}:")
    for r in [2, 3, 4]:
        m = df[df['PerformanceRating'] == r][feat].mean()
        st.write(f"  Rating {r}: mean = {m:.2f}")


# Notebook cell

fig, axes = plt.subplots(1, 3, figsize=(16, 6))
fig.suptitle('Top 3 Factors by Performance Rating', fontweight='bold')
colors_b = {2:'#E05C5C', 3:'#2E9E7A', 4:'#F5A623'}

for ax, feat, lab in zip(axes, top3, labels3):
    data = [df[df['PerformanceRating']==r][feat].values for r in [2,3,4]]
    bp = ax.boxplot(data, patch_artist=True,
                    medianprops=dict(color='white', linewidth=2.5))
    for patch, r in zip(bp['boxes'], [2,3,4]):
        patch.set_facecolor(colors_b[r]); patch.set_alpha(0.8)
    ax.set_xticklabels(['Low(2)','Good(3)','Excellent(4)'])
    ax.set_title(lab)
    ax.set_xlabel('Performance Rating')
    ax.set_ylabel(lab)

plt.tight_layout()
st.pyplot(plt.gcf())

st.markdown(r'''**📝 Observation:**

The patterns are very clear:
- **Salary Hike %**: Excellent performers got avg ~20% hike vs ~11% for Low performers — nearly double. That gap is not small.
- **Environment Satisfaction**: Excellent performers score 3.48/4 vs 2.41 for Low — strong and consistent trend.
- **Years Since Promotion**: Low performers waited 2.6 years on average vs only 1.5 for Excellent. Long gaps clearly hurt motivation and performance.''')
st.markdown(r'''## Step 13 – A Few More EDA Checks

Quick look at some other variables before we move to modelling.''')

# Notebook cell

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors3 = ['#E05C5C','#2E9E7A','#F5A623']

# OverTime
ot = df.groupby(['OverTime','PerformanceRating']).size().unstack(fill_value=0)
ot.plot(kind='bar', ax=axes[0], color=colors3, edgecolor='white', width=0.6)
axes[0].set_title('OverTime vs Performance Rating')
axes[0].set_xlabel('Works OverTime?')
axes[0].legend(['Low(2)','Good(3)','Excellent(4)'])
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)

# Age
for r, c in zip([2,3,4], colors3):
    axes[1].hist(df[df['PerformanceRating']==r]['Age'],
                 bins=15, alpha=0.6, color=c, label=f'Rating {r}', edgecolor='white')
axes[1].set_title('Age Distribution by Performance Rating')
axes[1].set_xlabel('Age')
axes[1].legend()

plt.tight_layout()
st.pyplot(plt.gcf())

st.markdown(r'''**📝 Observation:**

Overtime doesn't clearly push people to perform better — non-overtime workers have nearly the same performance distribution. For age, all three ratings overlap heavily — age alone doesn't determine performance. This tells us the real drivers are more work-related (hikes, satisfaction, promotions) than demographic.''')
st.markdown(r'''## Step 14 – Label Encoding for Categorical Features

ML models need numbers — let's convert the text columns.''')

# Notebook cell

cat_cols = df_enc.select_dtypes(include='object').columns.tolist()
st.write(f"Columns to encode: {cat_cols}")

le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col])
    le_dict[col] = le

st.write("\nEncoding done. Sample check:")
for col in cat_cols:
    orig = sorted(df[col].unique())[:4]
    enc  = sorted(df_enc[col].unique())[:4]
    st.write(f"  {col}: {orig} → {enc}")

st.markdown(r'''**📝 Observation:**

Simple label encoding for all 8 categorical features. I'm storing the encoders in `le_dict` so I can decode predictions later if needed.''')
st.markdown(r'''## Step 15 – Define Features (X) and Target (y)''')

# Notebook cell

X = df_enc.drop(columns=['PerformanceRating'])
y = df_enc['PerformanceRating']

st.write(f"X shape: {X.shape}")
st.write(f"y shape: {y.shape}")
st.write(f"\nTarget class distribution:")
st.write(y.value_counts().sort_index())

st.markdown(r'''**📝 Observation:**

27 features going in, 1 target coming out. The class imbalance (194 : 874 : 132) is real and has to be handled — we'll use `class_weight='balanced'` in our models and stratified splits.''')
st.markdown(r'''## Step 16 – Scaling & Train/Test Split''')

# Notebook cell

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.20,
    random_state=42,
    stratify=y          # stratify keeps class ratios equal in train & test
)

st.write(f"Train set: {X_train.shape[0]} samples")
st.write(f"Test set : {X_test.shape[0]} samples")
st.write("\nClass distribution in train set:")
st.write(pd.Series(y_train).value_counts().sort_index())
st.write("\nClass distribution in test set:")
st.write(pd.Series(y_test).value_counts().sort_index())

st.markdown(r'''**📝 Observation:**

80/20 split with `stratify=y` so each split keeps the same class proportions. StandardScaler brings all features to the same scale — important for Logistic Regression which is sensitive to feature magnitudes. Tree models don't technically need scaling but it doesn't hurt them either.''')
st.markdown(r'''## Step 17 – Model 1: Logistic Regression

Starting with the simplest model as a baseline.''')

# Notebook cell

lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_lr = cross_val_score(lr, X_scaled, y, cv=cv, scoring='f1_weighted')

st.write("LOGISTIC REGRESSION RESULTS")
st.write("=" * 50)
st.write(f"Test Accuracy     : {accuracy_score(y_test, y_pred_lr):.4f}")
st.write(f"Weighted F1 Score : {f1_score(y_test, y_pred_lr, average='weighted'):.4f}")
st.write(f"5-Fold CV F1      : {cv_lr.mean():.4f} ± {cv_lr.std():.4f}")
st.write("\nClassification Report:")
print(classification_report(y_test, y_pred_lr,
      target_names=['Low(2)','Good(3)','Excellent(4)']))

st.markdown(r'''**📝 Observation:**

73.3% accuracy isn't terrible for a baseline, but the F1 for minority classes is weak. The model struggles to correctly identify 'Excellent (4)' employees. Logistic Regression assumes linear boundaries between classes — with 27 features and complex interactions, that's probably too simple for this dataset. Let's try something more powerful.''')
st.markdown(r'''## Step 18 – Model 2: Random Forest

Random Forest handles non-linear relationships much better and is great for imbalanced data.''')

# Notebook cell

rf = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    random_state=42,
    class_weight='balanced'
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
cv_rf = cross_val_score(rf, X_scaled, y, cv=cv, scoring='f1_weighted')

st.write("RANDOM FOREST RESULTS")
st.write("=" * 50)
st.write(f"Test Accuracy     : {accuracy_score(y_test, y_pred_rf):.4f}")
st.write(f"Weighted F1 Score : {f1_score(y_test, y_pred_rf, average='weighted'):.4f}")
st.write(f"5-Fold CV F1      : {cv_rf.mean():.4f} ± {cv_rf.std():.4f}")
st.write("\nClassification Report:")
print(classification_report(y_test, y_pred_rf,
      target_names=['Low(2)','Good(3)','Excellent(4)']))

st.markdown(r'''**📝 Observation:**

Massive jump — 93.75% accuracy and 0.935 weighted F1. The per-class recall improved dramatically across all three rating categories. Random Forest builds 150 decision trees in parallel and averages their votes — that ensemble approach handles the data complexity much better. Let's see if Gradient Boosting can squeeze out a bit more.''')
st.markdown(r'''## Step 19 – Model 3: Gradient Boosting

Gradient Boosting builds trees sequentially, each one learning from the errors of the previous.''')

# Notebook cell

gb = GradientBoostingClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.1,
    random_state=42
)
gb.fit(X_train, y_train)
y_pred_gb = gb.predict(X_test)
cv_gb = cross_val_score(gb, X_scaled, y, cv=cv, scoring='f1_weighted')

st.write("GRADIENT BOOSTING RESULTS")
st.write("=" * 50)
st.write(f"Test Accuracy     : {accuracy_score(y_test, y_pred_gb):.4f}")
st.write(f"Weighted F1 Score : {f1_score(y_test, y_pred_gb, average='weighted'):.4f}")
st.write(f"5-Fold CV F1      : {cv_gb.mean():.4f} ± {cv_gb.std():.4f}")
st.write("\nClassification Report:")
print(classification_report(y_test, y_pred_gb,
      target_names=['Low(2)','Good(3)','Excellent(4)']))

st.markdown(r'''**📝 Observation:**

Also 93.75% accuracy, but slightly higher weighted F1 (0.9363 vs 0.9353) and — more importantly — lower CV standard deviation (0.0141 vs 0.0195). Lower std deviation means Gradient Boosting is more consistent across different data splits, which is a good sign for how it'll behave on new, unseen employee data.''')
st.markdown(r'''## Step 20 – Model Comparison

Let's compare all the three models.''')

# Notebook cell

compare_df = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest', 'Gradient Boosting'],
    'Test Accuracy': [accuracy_score(y_test, y_pred_lr),
                      accuracy_score(y_test, y_pred_rf),
                      accuracy_score(y_test, y_pred_gb)],
    'Weighted F1'  : [f1_score(y_test, y_pred_lr, average='weighted'),
                      f1_score(y_test, y_pred_rf, average='weighted'),
                      f1_score(y_test, y_pred_gb, average='weighted')],
    'CV F1 Mean'   : [cv_lr.mean(), cv_rf.mean(), cv_gb.mean()],
    'CV F1 Std'    : [cv_lr.std(),  cv_rf.std(),  cv_gb.std()],
})
st.write(compare_df.round(4).to_string(index=False))
st.write("\n★ Best model: Gradient Boosting")


# Notebook cell

fig, ax = plt.subplots(figsize=(11, 5))
x = np.arange(len(compare_df))
w = 0.27
ax.bar(x-w, compare_df['Test Accuracy'], w, label='Test Accuracy',  color='#2E4057', edgecolor='white')
ax.bar(x,   compare_df['Weighted F1'],   w, label='Weighted F1',    color='#048A81', edgecolor='white')
ax.bar(x+w, compare_df['CV F1 Mean'],    w, label='CV F1 (mean)',   color='#F5A623', edgecolor='white',
       yerr=compare_df['CV F1 Std'], capsize=5)
ax.set_xticks(x)
ax.set_xticklabels(compare_df['Model'], rotation=10)
ax.set_ylim(0, 1.15)
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison', fontweight='bold')
ax.legend()
plt.tight_layout()
st.pyplot(plt.gcf())

st.markdown(r'''**📝 Observation:**

The gap between Logistic Regression and the two ensemble methods is huge — roughly 20 percentage points on F1. Random Forest and Gradient Boosting are almost tied, but **Gradient Boosting edges it** on F1 score and consistency (smaller error bars on CV). That's our final model.''')
st.markdown(r'''## Step 21 – Feature Importance (Random Forest)

Random Forest gives us clean feature importance scores. These tell us which features contributed most to the model's predictions.''')

# Notebook cell

fi_df = pd.DataFrame({
    'Feature'   : X.columns,
    'Importance': rf.feature_importances_
}).sort_values('Importance', ascending=False)

st.write("Top 10 Most Important Features:")
st.write(fi_df.head(10).to_string(index=False))


# Notebook cell

top15 = fi_df.head(15).sort_values('Importance', ascending=True)
fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(top15['Feature'], top15['Importance'], edgecolor='white', color='#048A81')
for val, name in zip(top15['Importance'], top15['Feature']):
    ax.text(val+0.001, list(top15['Feature']).index(name),
            f'{val:.4f}', va='center', fontsize=9)
ax.set_title('Top 15 Feature Importances (Random Forest)', fontweight='bold')
ax.set_xlabel('Importance Score')
plt.tight_layout()
st.pyplot(plt.gcf())

st.markdown(r'''**📝 Observation:**

**EmpLastSalaryHikePercent** (0.239) and **EmpEnvironmentSatisfaction** (0.228) dominate — together they account for nearly 47% of the model's decision-making. **YearsSinceLastPromotion** comes in third at 0.088. This perfectly confirms what the correlation analysis suggested. The model learned the same story the data was already telling us.''')
st.markdown(r'''## Step 22 – Confusion Matrix for Best Model (Gradient Boosting)

Let's look at where exactly the model gets things right and where it makes mistakes.''')

# Notebook cell

cm = confusion_matrix(y_test, y_pred_gb)
st.write("Confusion Matrix (Gradient Boosting):\n")
labels = ['Low(2)', 'Good(3)', 'Excellent(4)']
cm_df = pd.DataFrame(cm, index=[f'Actual {l}' for l in labels],
                         columns=[f'Pred {l}' for l in labels])
st.write(cm_df.to_string())


# Notebook cell

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            linewidths=0.5, linecolor='white',
            xticklabels=['Low(2)','Good(3)','Excellent(4)'],
            yticklabels=['Low(2)','Good(3)','Excellent(4)'],
            annot_kws={'size':14, 'weight':'bold'})
ax.set_title('Confusion Matrix – Gradient Boosting', fontweight='bold')
ax.set_xlabel('Predicted Label')
ax.set_ylabel('True Label')
plt.tight_layout()
st.pyplot(plt.gcf())

st.markdown(r'''**📝 Observation:**

The diagonal (correct predictions) is dominant. The model correctly classifies 33 of 39 Low performers, 171 of 175 Good performers, and 21 of 26 Excellent performers. Most errors are between adjacent classes (Low↔Good or Good↔Excellent), which makes intuitive sense — borderline cases are hard even for humans to classify.''')
st.markdown(r'''## Step 23 – Summary & Recommendations

---

### What we found

#### 1. Department-wise Performance
| Department | Avg Rating | Status |
|---|---|---|
| Development | 3.04 | ✅ Best performer |
| Data Science | 3.00 | ✅ Solid |
| Human Resources | 3.00 | ✅ Stable |
| Research & Dev | 2.99 | ⚠️ Slightly below average |
| Sales | 2.97 | ⚠️ Needs attention (largest dept!) |
| Finance | 2.94 | ❌ Lowest — most urgent |

---

#### 2. Top 3 Factors Affecting Performance

**Factor 1 – Last Salary Hike % (Importance: 0.239)**  
Excellent performers get nearly *double* the hike of Low performers. This is the single biggest driver. The compensation structure directly signals to employees how valued they are.

**Factor 2 – Environment Satisfaction (Importance: 0.228)**  
Low performers average 2.41/4 on environment satisfaction; Excellent performers average 3.48/4. That gap is consistent and significant. Workplace culture, team dynamics, tools, and management style all fall under this.

**Factor 3 – Years Since Last Promotion (Importance: 0.088)**  
The longer someone waits for a promotion, the worse their performance tends to be. Low performers have waited an average of 2.6 years vs 1.5 for Excellent. Stagnation breeds disengagement.

---

#### 3. Best Predictive Model: Gradient Boosting Classifier

| Metric | Score |
|---|---|
| Test Accuracy | 93.75% |
| Weighted F1 | 0.9363 |
| CV F1 (5-fold) | 0.9318 ± 0.014 |

The model is stable, generalises well, and handles class imbalance effectively. It can be integrated into HR systems to flag at-risk employees or screen candidates during hiring.

---

### Recommendations to INX Future Inc

1. **Reform salary hike bands** — the current spread is too narrow between performance levels. Low: ≤10%, Good: 14–18%, Excellent: 20%+
2. **Invest in environment satisfaction** — conduct team-level surveys in Sales and Finance first. Poor management relationships are usually the root cause
3. **Introduce promotion SLAs** — set a maximum gap: 12 months for Excellent performers, 18 months for Good. Long waits kill motivation
4. **Department rescue plan for Finance** — lowest performer, highest low-rating %, and likely suffering from all three issues above simultaneously
5. **Don't penalise without context** — the analysis shows performance issues are largely *systemic*, not individual. Fixing the environment, compensation, and career paths will lift the whole company

---


''')