import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.impute import SimpleImputer # Used to handle residual NaNs before modeling

# --- CONFIGURATION ---
filePath = 'Motor_Vehicle_Collisions_Crashes.csv' 

# Columns needed for the project: Target creation, Features, and Time
columnsToKeep = [
    'CRASH DATE', 'CRASH TIME', 'BOROUGH', 'CONTRIBUTING FACTOR VEHICLE 1', 
    'VEHICLE TYPE CODE 1', 'NUMBER OF PERSONS INJURED', 'NUMBER OF PERSONS KILLED'
]

# --- PHASE 1 & 2: DATA LOAD AND TARGET DEFINITION ---
print("Starting data load and target definition...")

# Load only the necessary columns (usecols) and handle large file issues
df = pd.read_csv(filePath, low_memory=False, usecols=columnsToKeep) 

# Columns used to define the target (injury and fatality counts)
injuryCols = [
    'NUMBER OF PERSONS INJURED',
    'NUMBER OF PERSONS KILLED'
]

# Clean and convert injury columns to integers, assuming NaN means 0
for col in injuryCols:
    df.loc[:, col] = df[col].fillna(0).astype(int)
    
# Define the binary target variable (1 if any injury/fatality > 0, 0 otherwise)
df['Serious_Outcome'] = df[injuryCols].sum(axis=1).apply(lambda x: 1 if x > 0 else 0)

# Drop the source columns to prevent data leakage
df = df.drop(columns=injuryCols)

print("Target variable defined successfully.")
print("Serious Outcome Imbalance:")
print(df['Serious_Outcome'].value_counts(normalize=True))


# --- PHASE 3: FEATURE ENGINEERING (TIME & CATEGORICAL) ---

# 1. Time Feature Creation
df['crashTimestamp'] = df['CRASH DATE'] + ' ' + df['CRASH TIME']
df['crashTimestamp'] = pd.to_datetime(df['crashTimestamp'], errors='coerce') 
df = df.dropna(subset=['crashTimestamp'])
df = df.drop(columns=['CRASH DATE', 'CRASH TIME'])

# Extract Temporal Features
df['hour'] = df['crashTimestamp'].dt.hour 
df['dayOfWeek'] = df['crashTimestamp'].dt.dayofweek 
df = df.drop(columns=['crashTimestamp']) # Timestamp column no longer needed

print("Time features engineered successfully.")

# 2. Categorical Feature Cleaning (Consolidating Contributing Factor)
contribCol = 'CONTRIBUTING FACTOR VEHICLE 1'
threshold = 0.005 

# Identify top factors and consolidate the rest into 'OTHER'
topFactors = df[contribCol].value_counts(normalize=True)[
    df[contribCol].value_counts(normalize=True) > threshold
].index.tolist()

df['ContributingFactorClean'] = df[contribCol].apply(
    lambda x: x if x in topFactors else 'OTHER'
)
df['ContributingFactorClean'] = df['ContributingFactorClean'].fillna('UNKNOWN')
df = df.drop(columns=[contribCol])


# 3. One-Hot Encoding
categoricalFeatures = [
    'BOROUGH', 
    'VEHICLE TYPE CODE 1', 
    'ContributingFactorClean'
] 

# Encode categorical features into numerical format
dfEncoded = pd.get_dummies(
    df, 
    columns=categoricalFeatures, 
    prefix=categoricalFeatures, 
    drop_first=True
)


# --- PHASE 4: FINAL CLEANUP AND DATA SPLIT ---

# 1. Separate X and Y
X = dfEncoded.drop(columns=['Serious_Outcome'])
Y = dfEncoded['Serious_Outcome']

# 2. Final Numerical Imputation (Critical for handling residual NaNs/non-numeric columns)
#    We select only columns that are of float or int type to avoid the ValueError
numericCols = X.select_dtypes(include=np.number).columns
X = X[numericCols] 

# Use Imputer to replace any residual NaNs in the feature columns with 0
imputer = SimpleImputer(strategy='constant', fill_value=0)
X_imputed = imputer.fit_transform(X)
X = pd.DataFrame(X_imputed, columns=X.columns)

print(f"Data has {len(X.columns)} features and {len(X)} samples. Ready for training.")

# 3. Split the data for training and testing (80/20)
X_train, X_test, Y_train, Y_test = train_test_split(
    X, 
    Y, 
    test_size=0.2, 
    random_state=42, 
    stratify=Y 
)


# --- PHASE 5: MODEL TRAINING AND EVALUATION ---

# Initialize the model: class_weight='balanced' is vital due to the imbalance.
model = RandomForestClassifier(
    n_estimators=100, 
    random_state=42, 
    class_weight='balanced', 
    n_jobs=-1 
)

print("\nStarting model training...")
model.fit(X_train, Y_train) 
print("Training complete.")

# Prediction and Evaluation
Y_pred = model.predict(X_test)
f1_serious_outcome = f1_score(Y_test, Y_pred, pos_label=1)

print("\n--- FINAL MODEL EVALUATION ---")
print("Classification Report (Focus on F1-Score for Class 1):")
print(classification_report(Y_test, Y_pred))
print(f"\nFinal F1-Score for predicting Serious Outcomes: {f1_serious_outcome:.4f}")