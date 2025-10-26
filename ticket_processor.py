"""
Complete Ticket Processing Pipeline with Intelligence Layer
Integrates RAG + Response Generation + Smart Validation
"""

from rag_system import RAGSystem
from response_generator import ResponseGenerator
from intelligence_layer import IntelligenceLayer

class TicketProcessor:
    """Complete pipeline for processing support tickets with intelligence"""
    
    def __init__(self):
        """Initialize the complete system"""
        print("🚀 Initializing Intelligent Ticket Processor...")
        
        # Initialize intelligence layer
        self.intelligence = IntelligenceLayer()
        
        # Initialize RAG system
        self.rag = RAGSystem()
        
        # Initialize response generator
        self.response_gen = ResponseGenerator()
        
        print("✅ Intelligent Ticket Processor ready!\n")
    
    def process_ticket(self, customer_query, top_k=3, verbose=True):
        """Process a customer ticket with intelligence validation"""
        
        if verbose:
            print("\n" + "="*60)
            print("🎫 PROCESSING TICKET WITH INTELLIGENCE")
            print("="*60)
            print(f"\n📝 Customer Query: {customer_query}\n")
        
        # Step 1: Analyze query with intelligence layer
        if verbose:
            print("🧠 Step 1: Analyzing query intelligence...")
        
        analysis = self.intelligence.analyze_query(customer_query)
        
        # Check if valid support query
        if not analysis['is_valid']:
            if verbose:
                print(f"❌ Invalid Query Detected!")
                print(f"   Reason: {analysis['reason']}")
                print(f"   Confidence: {analysis['confidence']:.2%}")
            
            return {
                'query': customer_query,
                'valid': False,
                'analysis': analysis,
                'response': self._generate_invalid_query_response(customer_query, analysis),
                'similar_tickets': None
            }
        
        if verbose:
            print(f"✅ Valid support query")
            print(f"   Intent: {analysis['intent']} ({analysis['intent_confidence']:.2%})")
            print(f"   Sentiment: {analysis['sentiment']} ({analysis['sentiment_score']:.2%})")
            print(f"   Urgency: {analysis['urgency']}\n")
        
        # Step 2: Retrieve similar tickets
        if verbose:
            print("🔍 Step 2: Retrieving similar past tickets...")
        
        retrieved = self.rag.retrieve_similar_tickets(customer_query, top_k=top_k)
        
        if not retrieved:
            return {
                'query': customer_query,
                'valid': True,
                'analysis': analysis,
                'error': 'Failed to retrieve tickets',
                'response': None
            }
        
        if verbose:
            print(f"✅ Found {len(retrieved['documents'][0])} similar tickets\n")
            
            # Show similar tickets
            print("📋 Similar Past Tickets:")
            formatted = self.rag.format_retrieved_tickets(retrieved)
            for ticket in formatted:
                print(f"\n  {ticket['rank']}. [{ticket['category']}] - Similarity: {ticket['similarity']}")
                print(f"     {ticket['description'][:100]}...")
        
        # Step 3: Check if we should escalate based on low similarity
        best_similarity = float(formatted[0]['similarity'].rstrip('%')) / 100
        
        if best_similarity < 0.4 and analysis['urgency'] == 'HIGH':
            if verbose:
                print("\n⚠️ Low similarity + High urgency = Escalating to human")
            
            return {
                'query': customer_query,
                'valid': True,
                'analysis': analysis,
                'similar_tickets': formatted,
                'escalated': True,
                'response': self._generate_escalation_response(customer_query, analysis)
            }
        
        # Step 4: Generate response
        if verbose:
            print("\n🤖 Step 3: Generating AI response...")
        
        response = self.response_gen.generate_response(customer_query, retrieved)
        
        if verbose:
            print("✅ Response generated\n")
            print("="*60)
            print("💬 AI RESPONSE:")
            print("="*60)
            print(response)
            print("="*60)
        
        # Return complete result
        return {
            'query': customer_query,
            'valid': True,
            'analysis': analysis,
            'similar_tickets': formatted if verbose else retrieved,
            'response': response,
            'escalated': False,
            'top_k': top_k
        }
    
    def _generate_invalid_query_response(self, query, analysis):
        """Generate response for invalid/non-support queries"""
        
        return f"""I appreciate you reaching out! However, it seems your message might not be related to customer support.

**Your message:** "{query}"

**Why this might not be a support query:**
{analysis['reason']}

**How I can help:**
I'm designed to assist with:
- Product issues and defects
- Order inquiries and tracking
- Refunds and returns
- Billing questions
- Account help
- Technical support

**Please rephrase your question if you need support assistance.**

For example:
- "I need help with my order"
- "My product is not working"
- "How do I get a refund?"

If you have a genuine support issue, please provide more details and I'll be happy to help! 😊"""
    
    def _generate_escalation_response(self, query, analysis):
        """Generate response for escalated tickets"""
        
        urgency_msg = ""
        if analysis['urgency'] == 'HIGH':
            urgency_msg = "Your issue has been marked as **HIGH PRIORITY** due to urgency indicators."
        
        sentiment_msg = ""
        if analysis['sentiment'] == 'NEGATIVE':
            sentiment_msg = "We understand your frustration and apologize for any inconvenience."
        
        return f"""Thank you for contacting support. Your query has been received and requires human attention.

**Your Query:** {query}

**Status:** 🚨 **ESCALATED TO HUMAN AGENT**

{urgency_msg}

{sentiment_msg}

**What happens next:**
1. A specialized support agent will review your case
2. You'll receive a personalized response within 1-2 business hours
3. We'll ensure your issue is fully resolved

**Your Ticket Details:**
- Intent: {analysis['intent']}
- Urgency Level: {analysis['urgency']}
- Estimated Response Time: 1-2 hours

We appreciate your patience and will make this right for you!"""


def interactive_demo():
    """Interactive demo with intelligence layer"""
    
    print("\n" + "="*60)
    print("🎮 INTELLIGENT TICKET PROCESSOR DEMO")
    print("="*60)
    print("\nType 'quit' to exit\n")
    
    # Initialize processor
    processor = TicketProcessor()
    
    # Example queries to try
    print("💡 Try these example queries:")
    examples = [
        "I want to cancel my order",
        "Inception",  # Invalid - movie name
        "My product is broken and I'm very angry",
        "123456",  # Invalid - just numbers
        "How do I track my shipment?"
    ]
    for i, ex in enumerate(examples, 1):
        print(f"  {i}. {ex}")
    print()
    
    while True:
        # Get user input
        query = input("Enter customer query (or 'quit'): ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
        
        if not query:
            print("⚠️  Please enter a query\n")
            continue
        
        # Process ticket
        try:
            result = processor.process_ticket(query, top_k=3, verbose=True)
            print("\n" + "-"*60 + "\n")
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    interactive_demo()
