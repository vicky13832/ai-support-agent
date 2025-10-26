"""
Data Preparation Script
Cleans and prepares the customer support dataset for the AI agent
"""

import pandas as pd
import numpy as np

def explore_data():
    """Load and explore the raw dataset"""
    print("📊 Loading dataset...")
    
    # Try different possible filenames
    try:
        df = pd.read_csv('data/customer_support.csv')
    except FileNotFoundError:
        try:
            df = pd.read_csv('data/customer_support_tickets.csv')
        except FileNotFoundError:
            print("❌ Error: CSV file not found in data/ folder")
            print("Please make sure the file is named 'customer_support.csv'")
            return None
    
    print(f"✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns\n")
    
    # Display basic info
    print("📋 Column Names:")
    print(df.columns.tolist())
    print("\n")
    
    print("📊 First 3 rows:")
    print(df.head(3))
    print("\n")
    
    print("🔍 Dataset Info:")
    print(df.info())
    print("\n")
    
    print("📈 Missing Values:")
    print(df.isnull().sum())
    print("\n")
    
    # Check ticket types/categories
    if 'Ticket Type' in df.columns:
        print("🏷️ Ticket Types Distribution:")
        print(df['Ticket Type'].value_counts())
        print("\n")
    
    return df


def clean_data(df):
    """Clean and prepare the dataset"""
    print("🧹 Cleaning data...")
    
    # Common column name variations - adjust based on what you see
    column_mapping = {
        'Ticket ID': 'ticket_id',
        'ticket_id': 'ticket_id',
        'ID': 'ticket_id',
        
        'Ticket Description': 'description',
        'Description': 'description',
        'Issue': 'description',
        'Customer Message': 'description',
        
        'Ticket Type': 'category',
        'Type': 'category',
        'Category': 'category',
        
        'Resolution': 'resolution',
        'Agent Response': 'resolution',
        'Response': 'resolution',
        
        'Status': 'status',
        'Ticket Status': 'status'
    }
    
    # Rename columns to standard names
    df_clean = df.rename(columns=column_mapping)
    
    # Print available columns after mapping
    print(f"Available columns after mapping: {df_clean.columns.tolist()}\n")
    
    # Select only the columns we need
    required_cols = ['ticket_id', 'description', 'category', 'resolution']
    
    # Check which columns exist
    existing_cols = [col for col in required_cols if col in df_clean.columns]
    print(f"Using columns: {existing_cols}\n")
    
    if 'description' not in existing_cols:
        print("❌ Error: Could not find description/issue column")
        print("Available columns:", df_clean.columns.tolist())
        return None
    
    # Create ticket_id if not exists
    if 'ticket_id' not in existing_cols:
        print("⚠️ No ticket ID found, creating sequential IDs...")
        df_clean['ticket_id'] = range(1, len(df_clean) + 1)
        existing_cols.append('ticket_id')
    
    # Use only existing columns
    df_clean = df_clean[existing_cols].copy()
    
    # Drop rows with missing descriptions
    initial_rows = len(df_clean)
    df_clean = df_clean.dropna(subset=['description'])
    print(f"Removed {initial_rows - len(df_clean)} rows with missing descriptions")
    
    # Fill missing values in other columns
    if 'category' in df_clean.columns:
        df_clean['category'] = df_clean['category'].fillna('General')
    else:
        df_clean['category'] = 'General'
        
    if 'resolution' in df_clean.columns:
        df_clean['resolution'] = df_clean['resolution'].fillna('No resolution provided')
    else:
        df_clean['resolution'] = 'Resolution will be provided'
    
    # Clean text fields
    df_clean['description'] = df_clean['description'].astype(str).str.strip()
    
    # Remove duplicates
    initial_rows = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=['description'])
    print(f"Removed {initial_rows - len(df_clean)} duplicate tickets")
    
    # Remove very short descriptions (likely invalid)
    df_clean = df_clean[df_clean['description'].str.len() > 20]
    
    # Reset index
    df_clean = df_clean.reset_index(drop=True)
    
    print(f"\n✅ Cleaned dataset: {len(df_clean)} tickets ready to use\n")
    
    return df_clean


def save_clean_data(df_clean):
    """Save the cleaned dataset"""
    output_path = 'data/clean_tickets.csv'
    df_clean.to_csv(output_path, index=False)
    print(f"💾 Saved cleaned data to: {output_path}")
    
    # Display sample
    print("\n📋 Sample of cleaned data:")
    print(df_clean.head(3))
    print("\n")
    
    # Display statistics
    print("📊 Final Statistics:")
    print(f"Total tickets: {len(df_clean)}")
    if 'category' in df_clean.columns:
        print(f"Categories: {df_clean['category'].nunique()}")
        print("\nCategory distribution:")
        print(df_clean['category'].value_counts())


def main():
    """Main execution function"""
    print("=" * 60)
    print("🚀 AI SUPPORT AGENT - DATA PREPARATION")
    print("=" * 60)
    print("\n")
    
    # Step 1: Explore
    df = explore_data()
    if df is None:
        return
    
    print("\n" + "=" * 60 + "\n")
    
    # Step 2: Clean
    df_clean = clean_data(df)
    if df_clean is None:
        return
    
    print("\n" + "=" * 60 + "\n")
    
    # Step 3: Save
    save_clean_data(df_clean)
    
    print("\n" + "=" * 60)
    print("✅ DATA PREPARATION COMPLETE!")
    print("=" * 60)
    print("\nNext step: Run the RAG system builder")


if __name__ == "__main__":
    main()
