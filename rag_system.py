"""
RAG System - Retrieval Augmented Generation (ONNX Version for Windows)
Builds vector database and retrieves similar tickets
"""

import pandas as pd
import chromadb
from chromadb.config import Settings
import os
from tqdm import tqdm
import numpy as np

# Use ONNX runtime instead of PyTorch
try:
    from sentence_transformers import SentenceTransformer
    USE_SENTENCE_TRANSFORMERS = True
except Exception as e:
    print(f"⚠️  PyTorch issue detected. Using alternative embedding method...")
    USE_SENTENCE_TRANSFORMERS = False

class RAGSystem:
    """RAG System for customer support tickets"""
    
    def __init__(self, db_path="./chroma_db"):
        """Initialize RAG system"""
        print("🤖 Initializing RAG System (Windows-compatible version)...")
        
        # We'll use ChromaDB's built-in embedding function as fallback
        print("📥 Using ChromaDB's default embedding function")
        self.model = None  # Will use ChromaDB's embeddings
        
        # Initialize ChromaDB
        print(f"💾 Initializing ChromaDB at: {db_path}")
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Collection name
        self.collection_name = "support_tickets"
        
    def build_vector_store(self, csv_path='data/clean_tickets.csv', batch_size=100):
        """Build vector store from cleaned tickets"""
        
        print("\n" + "="*60)
        print("🏗️  BUILDING VECTOR STORE")
        print("="*60 + "\n")
        
        # Load data
        print(f"📊 Loading tickets from: {csv_path}")
        df = pd.read_csv(csv_path)
        print(f"✅ Loaded {len(df)} tickets\n")
        
        # Create or get collection with default embedding function
        try:
            collection = self.client.get_collection(name=self.collection_name)
            print(f"📦 Found existing collection with {collection.count()} documents")
            
            print("\n⚠️  Collection already exists!")
            response = input("Do you want to rebuild it? (yes/no): ").strip().lower()
            
            if response in ['yes', 'y']:
                print("🗑️  Deleting old collection...")
                self.client.delete_collection(name=self.collection_name)
                # Create with default embedding function
                collection = self.client.create_collection(
                    name=self.collection_name,
                    metadata={"description": "Customer support tickets"}
                )
                print("✅ Created new collection with built-in embeddings")
            else:
                print("✅ Using existing collection")
                return collection
                
        except Exception:
            # Create with default embedding function
            collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"description": "Customer support tickets"}
            )
            print("✅ Created new collection with built-in embeddings")
        
        print(f"\n🔄 Processing {len(df)} tickets in batches of {batch_size}...")
        
        # Process in batches (ChromaDB will auto-embed)
        for start_idx in tqdm(range(0, len(df), batch_size), desc="Adding tickets"):
            end_idx = min(start_idx + batch_size, len(df))
            batch = df.iloc[start_idx:end_idx]
            
            ids = []
            documents = []
            metadatas = []
            
            for _, row in batch.iterrows():
                # Create document text
                doc_text = f"Category: {row['category']}\nIssue: {row['description']}"
                
                ids.append(str(row['ticket_id']))
                documents.append(doc_text)
                metadatas.append({
                    'category': str(row['category']),
                    'description': str(row['description'])[:500],
                    'resolution': str(row['resolution'])[:500] if pd.notna(row['resolution']) else 'No resolution'
                })
            
            # Add batch - ChromaDB handles embeddings automatically
            collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas
            )
        
        print(f"\n✅ Successfully stored {len(df)} tickets in vector database!")
        print(f"📊 Collection stats: {collection.count()} documents")
        
        return collection
    
    def get_collection(self):
        """Get existing collection"""
        try:
            collection = self.client.get_collection(name=self.collection_name)
            return collection
        except Exception as e:
            print(f"❌ Error: Collection not found. Run build_vector_store() first.")
            return None
    
    def retrieve_similar_tickets(self, query, top_k=3):
        """Retrieve most similar past tickets"""
        
        collection = self.get_collection()
        if collection is None:
            return None
        
        # ChromaDB will auto-embed the query
        results = collection.query(
            query_texts=[query],
            n_results=top_k
        )
        
        return results
    
    def format_retrieved_tickets(self, results):
        """Format retrieved tickets for display"""
        
        if not results or not results['documents'][0]:
            return "No similar tickets found."
        
        formatted = []
        for i, (doc, meta, distance) in enumerate(zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        )):
            similarity = 1 - (distance / 2)  # Normalize distance to similarity
            formatted.append({
                'rank': i + 1,
                'category': meta['category'],
                'description': meta['description'],
                'resolution': meta['resolution'],
                'similarity': f"{max(0, similarity):.2%}"
            })
        
        return formatted


def main():
    """Main execution - Build the vector store"""
    
    print("\n" + "="*60)
    print("🚀 RAG SYSTEM BUILDER (Windows-Compatible)")
    print("="*60 + "\n")
    
    # Initialize RAG system
    rag = RAGSystem()
    
    # Build vector store
    collection = rag.build_vector_store()
    
    print("\n" + "="*60)
    print("✅ RAG SYSTEM READY!")
    print("="*60)
    
    # Test retrieval
    print("\n🧪 Testing retrieval with sample query...")
    test_query = "I can't log into my account"
    print(f"Query: '{test_query}'")
    
    results = rag.retrieve_similar_tickets(test_query, top_k=3)
    
    if results:
        print("\n📋 Top 3 Similar Tickets:")
        formatted = rag.format_retrieved_tickets(results)
        for ticket in formatted:
            print(f"\n{ticket['rank']}. [{ticket['category']}] - Similarity: {ticket['similarity']}")
            print(f"   Issue: {ticket['description'][:150]}...")
            print(f"   Resolution: {ticket['resolution'][:150]}...")
    
    print("\n" + "="*60)
    print("🎉 Vector database built successfully!")
    print("="*60)
    print("\nNext: Create response generation with Groq API")


if __name__ == "__main__":
    main()