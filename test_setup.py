"""
Test Setup Script
Verifies that all components are properly installed and working
"""

import sys

def test_imports():
    """Test all required package imports"""
    print("🧪 Testing package imports...\n")
    
    tests = {
        "Streamlit": lambda: __import__('streamlit'),
        "Pandas": lambda: __import__('pandas'),
        "ChromaDB": lambda: __import__('chromadb'),
        "Sentence Transformers": lambda: __import__('sentence_transformers'),
        "Transformers": lambda: __import__('transformers'),
        "Groq": lambda: __import__('groq'),
        "Plotly": lambda: __import__('plotly'),
        "Torch": lambda: __import__('torch'),
        "Scikit-learn": lambda: __import__('sklearn'),
        "Dotenv": lambda: __import__('dotenv')
    }
    
    failed = []
    for name, import_func in tests.items():
        try:
            import_func()
            print(f"✅ {name:25} - OK")
        except ImportError as e:
            print(f"❌ {name:25} - FAILED")
            failed.append(name)
    
    print("\n" + "=" * 50)
    if failed:
        print(f"❌ {len(failed)} package(s) failed to import:")
        for pkg in failed:
            print(f"   - {pkg}")
        print("\nRun: pip install -r requirements.txt")
        return False
    else:
        print("✅ All packages imported successfully!")
        return True


def test_data():
    """Test if data files exist"""
    import os
    print("\n🧪 Testing data files...\n")
    
    files_to_check = [
        'data/clean_tickets.csv'
    ]
    
    failed = []
    for file_path in files_to_check:
        if os.path.exists(file_path):
            print(f"✅ {file_path:30} - Found")
        else:
            print(f"❌ {file_path:30} - Not Found")
            failed.append(file_path)
    
    print("\n" + "=" * 50)
    if failed:
        print(f"❌ {len(failed)} file(s) missing:")
        for f in failed:
            print(f"   - {f}")
        print("\nRun: python data_prep.py")
        return False
    else:
        print("✅ All data files found!")
        return True


def test_data_content():
    """Test if data has proper content"""
    import pandas as pd
    
    print("\n🧪 Testing data content...\n")
    
    try:
        df = pd.read_csv('data/clean_tickets.csv')
        
        print(f"✅ Data loaded: {len(df)} rows")
        print(f"✅ Columns: {df.columns.tolist()}")
        
        required_cols = ['description']
        missing = [col for col in required_cols if col not in df.columns]
        
        if missing:
            print(f"❌ Missing required columns: {missing}")
            return False
        
        if len(df) < 10:
            print("⚠️  Warning: Dataset has fewer than 10 rows")
        
        print("\n" + "=" * 50)
        print("✅ Data content is valid!")
        return True
        
    except Exception as e:
        print(f"❌ Error reading data: {e}")
        return False


def test_model_download():
    """Test if we can download a small model"""
    print("\n🧪 Testing model download capability...\n")
    
    try:
        from sentence_transformers import SentenceTransformer
        print("Downloading test model (this may take a minute)...")
        model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Test encoding
        test_text = "This is a test"
        embedding = model.encode(test_text)
        
        print(f"✅ Model downloaded and working!")
        print(f"✅ Embedding dimension: {len(embedding)}")
        print("\n" + "=" * 50)
        return True
        
    except Exception as e:
        print(f"❌ Model download failed: {e}")
        print("\n" + "=" * 50)
        return False


def main():
    """Run all tests"""
    print("=" * 60)
    print("🚀 AI SUPPORT AGENT - SETUP VERIFICATION")
    print("=" * 60)
    print("\n")
    
    results = {
        "Package Imports": test_imports(),
        "Data Files": test_data(),
        "Data Content": test_data_content(),
        "Model Download": test_model_download()
    }
    
    print("\n" + "=" * 60)
    print("📊 TEST SUMMARY")
    print("=" * 60)
    
    for test_name, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name:20} {status}")
    
    print("\n" + "=" * 60)
    
    if all(results.values()):
        print("🎉 ALL TESTS PASSED! Setup is complete!")
        print("=" * 60)
        print("\n✅ You're ready to move to HOUR 1-3: Building the RAG System")
        return 0
    else:
        print("⚠️  Some tests failed. Please fix the issues above.")
        print("=" * 60)
        return 1


if __name__ == "__main__":
    sys.exit(main())
