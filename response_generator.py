"""
Response Generator - Uses Groq API to generate responses
"""

import os
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class ResponseGenerator:
    """Generate responses using Groq API"""
    
    def __init__(self, model="llama-3.1-8b-instant"):
        """Initialize response generator"""
        
        # Get API key
        api_key = os.getenv('GROQ_API_KEY')
        if not api_key:
            raise ValueError("❌ GROQ_API_KEY not found in .env file!")
        
        self.client = Groq(api_key=api_key)
        self.model = model
        print(f"✅ Response Generator initialized with model: {model}")
    
    def generate_response(self, query, retrieved_tickets, include_citations=True):
        """Generate response based on query and retrieved context"""
        
        # Format context from retrieved tickets
        context = self._format_context(retrieved_tickets)
        
        # Create prompt
        prompt = self._create_prompt(query, context, include_citations)
        
        try:
            # Call Groq API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful and professional customer support agent. Provide clear, empathetic, and actionable responses based on past ticket resolutions."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=500,
                top_p=1,
                stream=False
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"❌ Error generating response: {str(e)}"
    
    def _format_context(self, retrieved_tickets):
        """Format retrieved tickets as context"""
        
        if not retrieved_tickets or not retrieved_tickets['documents'][0]:
            return "No similar past tickets found."
        
        context = ""
        for i, (doc, meta) in enumerate(zip(
            retrieved_tickets['documents'][0],
            retrieved_tickets['metadatas'][0]
        ), 1):
            context += f"\n--- Past Ticket {i} ---\n"
            context += f"Category: {meta['category']}\n"
            context += f"Customer Issue: {meta['description'][:300]}\n"
            
            if meta['resolution'] and meta['resolution'] != 'No resolution':
                context += f"Resolution: {meta['resolution'][:300]}\n"
            else:
                context += "Resolution: Not available\n"
        
        return context
    
    def _create_prompt(self, query, context, include_citations):
        """Create the prompt for LLM"""
        
        citation_instruction = ""
        if include_citations:
            citation_instruction = "\nWhen referencing information from past tickets, cite them like [Ticket 1] or [Ticket 2]."
        
        prompt = f"""You are a customer support agent helping with a customer query.

PAST SIMILAR TICKETS:
{context}

CURRENT CUSTOMER QUERY:
{query}

Please provide a helpful, professional, and empathetic response to the customer. 
- Address their specific concern
- Provide actionable steps if applicable
- Be concise but thorough
- Maintain a friendly, supportive tone{citation_instruction}

RESPONSE:"""
        
        return prompt


def test_response_generator():
    """Test the response generator"""
    
    print("\n" + "="*60)
    print("🧪 TESTING RESPONSE GENERATOR")
    print("="*60 + "\n")
    
    # Initialize
    try:
        generator = ResponseGenerator()
    except ValueError as e:
        print(e)
        print("\n⚠️  Make sure you have GROQ_API_KEY in your .env file!")
        return
    
    # Mock retrieved tickets (simulating RAG retrieval)
    mock_retrieved = {
        'documents': [[
            "Category: Technical issue\nIssue: Customer cannot log into their account after password reset",
            "Category: Technical issue\nIssue: User reports login failure with correct credentials"
        ]],
        'metadatas': [[
            {
                'category': 'Technical issue',
                'description': 'Customer cannot log into their account after password reset',
                'resolution': 'Cleared browser cache and cookies. Asked customer to reset password again using forgot password link. Issue resolved.'
            },
            {
                'category': 'Technical issue',
                'description': 'User reports login failure with correct credentials',
                'resolution': 'Account was temporarily locked due to multiple failed attempts. Unlocked account and sent new verification email.'
            }
        ]]
    }
    
    # Test query
    test_query = "I can't log into my account even after resetting my password"
    
    print(f"📝 Test Query: {test_query}\n")
    print("🤖 Generating response...\n")
    
    # Generate response
    response = generator.generate_response(test_query, mock_retrieved)
    
    print("="*60)
    print("💬 GENERATED RESPONSE:")
    print("="*60)
    print(response)
    print("="*60)
    
    print("\n✅ Response generator is working!")


if __name__ == "__main__":
    test_response_generator()
