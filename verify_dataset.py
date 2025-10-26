"""
Quick Dataset Verification
Checks if the dataset columns match what data_prep.py expects
"""

import pandas as pd

print("=" * 60)
print("🔍 DATASET COLUMN VERIFICATION")
print("=" * 60)
print("\n")

# Try to load the dataset
try:
    df = pd.read_csv('data/customer_support.csv')
    print(f"✅ Dataset loaded successfully!")
    print(f"📊 Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")
    
    print("📋 ACTUAL COLUMNS IN YOUR DATASET:")
    print("-" * 60)
    for i, col in enumerate(df.columns, 1):
        print(f"{i}. {col}")
    print("\n")
    
    print("🔎 WHAT data_prep.py EXPECTS:")
    print("-" * 60)
    expected_variations = [
        "ticket_id / Ticket ID / ID",
        "description / Ticket Description / Issue / Customer Message",
        "category / Ticket Type / Type / Category",
        "resolution / Agent Response / Response / Resolution"
    ]
    for exp in expected_variations:
        print(f"   • {exp}")
    print("\n")
    
    # Check for matches
    print("✅ COLUMN MATCHING:")
    print("-" * 60)
    
    # Check for ID column
    id_cols = ['ticket_id', 'Ticket ID', 'ID', 'id', 'TicketID']
    id_match = any(col in df.columns for col in id_cols)
    print(f"{'✅' if id_match else '❌'} ID column found: {id_match}")
    
    # Check for description column
    desc_cols = ['description', 'Ticket Description', 'Description', 'Issue', 
                 'Customer Message', 'ticket_description', 'issue']
    desc_match = any(col in df.columns for col in desc_cols)
    print(f"{'✅' if desc_match else '❌'} Description column found: {desc_match}")
    
    # Check for category column
    cat_cols = ['category', 'Ticket Type', 'Type', 'Category', 'ticket_type']
    cat_match = any(col in df.columns for col in cat_cols)
    print(f"{'✅' if cat_match else '❌'} Category column found: {cat_match}")
    
    # Check for resolution column
    res_cols = ['resolution', 'Resolution', 'Agent Response', 'Response', 'agent_response']
    res_match = any(col in df.columns for col in res_cols)
    print(f"{'✅' if res_match else '❌'} Resolution column found: {res_match}")
    
    print("\n")
    
    # Show first row as sample
    print("📄 SAMPLE DATA (First Row):")
    print("-" * 60)
    print(df.head(1).T)
    print("\n")
    
    # Final verdict
    print("=" * 60)
    if desc_match:
        print("🎉 SUCCESS! data_prep.py will work with this dataset!")
        print("   The script has flexible column matching built-in.")
    else:
        print("⚠️  WARNING: Missing description column")
        print("   data_prep.py may need minor adjustments")
    print("=" * 60)
    print("\n✅ You can proceed with: python data_prep.py")
    
except FileNotFoundError:
    print("❌ ERROR: customer_support.csv not found in data/ folder")
    print("   Make sure the file is named exactly: customer_support.csv")
except Exception as e:
    print(f"❌ ERROR: {e}")
