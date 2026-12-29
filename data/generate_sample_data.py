"""
Generates a realistic IBM Telco Customer Churn sample dataset.
Features match the canonical Telco Customer Churn schema with realistic
business characteristics and statistical distributions.
"""

import random
import numpy as np
import pandas as pd
from pathlib import Path

def generate_telco_churn_data(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    random.seed(seed)
    np.random.seed(seed)

    records = []
    
    contract_types = ["Month-to-month", "One year", "Two year"]
    contract_weights = [0.55, 0.24, 0.21]
    
    internet_types = ["Fiber optic", "DSL", "No"]
    internet_weights = [0.44, 0.34, 0.22]
    
    payment_methods = [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    payment_weights = [0.34, 0.23, 0.22, 0.21]
    
    for i in range(1, n_samples + 1):
        cid = f"{random.randint(1000, 9999)}-{chr(random.randint(65, 90))}{chr(random.randint(65, 90))}{chr(random.randint(65, 90))}{chr(random.randint(65, 90))}{chr(random.randint(65, 90))}"
        gender = random.choice(["Female", "Male"])
        senior = 1 if random.random() < 0.16 else 0
        partner = "Yes" if random.random() < 0.48 else "No"
        dependents = "Yes" if (partner == "Yes" and random.random() < 0.50) or (partner == "No" and random.random() < 0.10) else "No"
        
        contract = random.choices(contract_types, weights=contract_weights)[0]
        
        # Tenure distribution depends on contract
        if contract == "Month-to-month":
            tenure = int(np.random.exponential(scale=14)) + 1
            tenure = min(tenure, 72)
        elif contract == "One year":
            tenure = random.randint(12, 60)
        else: # Two year
            tenure = random.randint(24, 72)
            
        phone_service = "No" if random.random() < 0.09 else "Yes"
        if phone_service == "No":
            multiple_lines = "No phone service"
        else:
            multiple_lines = "Yes" if random.random() < 0.42 else "No"
            
        internet_service = random.choices(internet_types, weights=internet_weights)[0]
        
        if internet_service == "No":
            online_sec = "No internet service"
            online_bck = "No internet service"
            dev_prot = "No internet service"
            tech_sup = "No internet service"
            stream_tv = "No internet service"
            stream_mov = "No internet service"
            monthly = round(random.uniform(18.5, 25.5), 2)
        else:
            online_sec = "Yes" if random.random() < 0.29 else "No"
            online_bck = "Yes" if random.random() < 0.34 else "No"
            dev_prot = "Yes" if random.random() < 0.34 else "No"
            tech_sup = "Yes" if random.random() < 0.29 else "No"
            stream_tv = "Yes" if random.random() < 0.38 else "No"
            stream_mov = "Yes" if random.random() < 0.39 else "No"
            
            base_price = 70.0 if internet_service == "Fiber optic" else 45.0
            add_ons = sum([
                15.0 if multiple_lines == "Yes" else 0,
                5.0 if online_sec == "Yes" else 0,
                5.0 if online_bck == "Yes" else 0,
                5.0 if dev_prot == "Yes" else 0,
                5.0 if tech_sup == "Yes" else 0,
                10.0 if stream_tv == "Yes" else 0,
                10.0 if stream_mov == "Yes" else 0,
            ])
            monthly = round(base_price + add_ons + random.uniform(-4.0, 4.0), 2)
            
        paperless = "Yes" if random.random() < 0.59 else "No"
        payment_method = random.choices(payment_methods, weights=payment_weights)[0]
        
        # Calculate realistic Churn probability based on known business factors
        # 1. Contract: Month-to-month is huge churn driver
        prob = 0.05
        if contract == "Month-to-month":
            prob += 0.35
        elif contract == "One year":
            prob += 0.08
        else:
            prob += 0.02
            
        # 2. Tenure: Early tenure customers churn more
        if tenure <= 6:
            prob += 0.20
        elif tenure <= 12:
            prob += 0.10
        elif tenure >= 48:
            prob -= 0.10
            
        # 3. Fiber optic without tech support
        if internet_service == "Fiber optic":
            prob += 0.12
            if tech_sup == "No":
                prob += 0.10
        elif internet_service == "No":
            prob -= 0.10
            
        # 4. Payment method
        if payment_method == "Electronic check":
            prob += 0.12
            
        # 5. Senior citizen
        if senior == 1:
            prob += 0.06
            
        # Clamp probability
        prob = max(0.02, min(0.85, prob))
        churn = "Yes" if random.random() < prob else "No"
        
        total_charges = round(monthly * tenure + random.uniform(-10.0, 10.0), 2)
        if total_charges < monthly:
            total_charges = monthly
            
        records.append({
            "customerID": cid,
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_sec,
            "OnlineBackup": online_bck,
            "DeviceProtection": dev_prot,
            "TechSupport": tech_sup,
            "StreamingTV": stream_tv,
            "StreamingMovies": stream_mov,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly,
            "TotalCharges": total_charges,
            "Churn": churn
        })
        
    df = pd.DataFrame(records)
    
    # Introduce a few realistic blank string TotalCharges for tenure == 0 or 1 like in IBM dataset
    # (11 rows in the standard 7043 IBM dataset have blank ' ')
    mask_blank = (df["tenure"] <= 1) & (df.index % 150 == 0)
    df.loc[mask_blank, "TotalCharges"] = np.nan
    
    return df

if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent
    out_file = out_dir / "telco_churn.csv"
    df = generate_telco_churn_data(n_samples=3000, seed=42)
    df.to_csv(out_file, index=False)
    print(f"Generated {len(df)} records to {out_file}")
    print(f"Overall Churn Rate: {(df['Churn'] == 'Yes').mean():.2%}")
    print("\nChurn Rate by Contract:")
    print(df.groupby("Contract")["Churn"].apply(lambda x: (x == "Yes").mean()))
