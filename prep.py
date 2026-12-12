import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

print("Loading CSV files...")
orders = pd.read_csv("Amazon Sale Report.csv", low_memory=False)
inventory = pd.read_csv("Sale Report.csv", low_memory=False)

# --- Clean Amazon Sale Report ---
orders.columns = orders.columns.str.strip()
orders = orders.drop(columns=[c for c in ["index", "Unnamed: 22"] if c in orders.columns])

orders["Date"] = pd.to_datetime(orders["Date"], format="%m-%d-%y", errors="coerce")
orders = orders.dropna(subset=["Date"])

orders["Amount"] = pd.to_numeric(orders["Amount"], errors="coerce").fillna(0.0)
orders["Qty"] = pd.to_numeric(orders["Qty"], errors="coerce").fillna(0).astype(int)
orders["ship-state"] = orders["ship-state"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
orders["Category"] = orders["Category"].fillna("Unknown").astype(str).str.strip()
orders["Fulfilment"] = orders["Fulfilment"].fillna("Unknown").astype(str).str.strip()
orders["ship-service-level"] = orders["ship-service-level"].fillna("Standard").astype(str).str.strip()
orders["B2B"] = orders["B2B"].fillna(False).astype(bool)

orders["is_cancelled"] = orders["Status"].str.contains("Cancelled", case=False, na=False).astype(int)

# --- Clean Sale Report (Inventory) ---
inventory.columns = inventory.columns.str.strip()
inventory = inventory.drop(columns=[c for c in ["index"] if c in inventory.columns])
inventory = inventory.dropna(subset=["SKU Code"])
inventory["Stock"] = pd.to_numeric(inventory["Stock"], errors="coerce").fillna(0).astype(int)
inventory["SKU Code"] = inventory["SKU Code"].astype(str).str.strip()

orders.to_parquet("clean_orders.parquet", index=False)
inventory.to_parquet("clean_inventory.parquet", index=False)
print(f"Saved clean_orders.parquet ({len(orders):,} rows) and clean_inventory.parquet ({len(inventory):,} rows)")

# --- Train Fast Cancellation Risk Model ---
features = ["Category", "Fulfilment", "ship-service-level", "ship-state", "Qty", "Amount", "B2B"]
sample = orders[features + ["is_cancelled"]].sample(n=min(30000, len(orders)), random_state=42)

cat_cols = ["Category", "Fulfilment", "ship-service-level", "ship-state"]
num_cols = ["Qty", "Amount", "B2B"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols),
    ]
)

model = Pipeline(
    steps=[
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=60, max_depth=10, random_state=42, n_jobs=-1)),
    ]
)

print("Training cancellation risk model...")
model.fit(sample[features], sample["is_cancelled"])
joblib.dump(model, "cancel_model.joblib")
print("Saved cancel_model.joblib.")