"""
Intelligence Layer - Query Validation, Classification, and Sentiment Analysis
Makes the system smarter at understanding and routing queries
"""

from transformers import pipeline
import re

class IntelligenceLayer:
    """Intelligence layer for query analysis"""
    
    def __init__(self):
        """Initialize classifiers"""
        print("🧠 Initializing Intelligence Layer...")
        
        # Zero-shot classification (no training needed!)
        try:
            self.classifier = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli"
            )
            print("✅ Intent classifier loaded")
        except Exception as e:
            print(f"⚠️ Classifier not available: {e}")
            self.classifier = None
        
        # Sentiment analysis
        try:
            self.sentiment_analyzer = pipeline(
                "sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english"
            )
            print("✅ Sentiment analyzer loaded")
        except Exception as e:
            print(f"⚠️ Sentiment analyzer not available: {e}")
            self.sentiment_analyzer = None
        
        # Support-related categories
        self.support_categories = [
            "product_issue",
            "refund_request", 
            "order_inquiry",
            "billing_question",
            "technical_support",
            "cancellation",
            "shipping_tracking",
            "account_help"
        ]
        
        # Non-support categories (to detect irrelevant queries)
        self.non_support_categories = [
            "movie_entertainment",
            "general_conversation",
            "random_topic",
            "greeting_only"
        ]
        
        print("✅ Intelligence Layer ready!\n")
    
    def is_support_related(self, query):
        """
        Determine if query is support-related
        Returns: (is_support, confidence, reason)
        """
        
        # Basic checks first (fast)
        query_lower = query.lower().strip()
        
        # Check 1: Very short queries
        if len(query_lower) < 5:
            return False, 0.0, "Query too short"
        
        # Check 2: Common support keywords
        support_keywords = [
            'help', 'issue', 'problem', 'refund', 'cancel', 'order',
            'product', 'broken', 'defective', 'return', 'exchange',
            'billing', 'charged', 'payment', 'account', 'login',
            'password', 'shipping', 'delivery', 'tracking', 'where',
            'when', 'how', 'support', 'customer', 'service', 'fix'
        ]
        
        has_support_keyword = any(keyword in query_lower for keyword in support_keywords)
        
        # Check 3: Question indicators
        question_indicators = ['?', 'how', 'what', 'when', 'where', 'why', 'can', 'could', 'would']
        has_question = any(indicator in query_lower for indicator in question_indicators)
        
        # Check 4: Common non-support patterns
        non_support_patterns = [
            r'^[A-Z][a-z]+$',  # Single word (likely a name)
            r'^\d+$',  # Just numbers
            r'^hi$|^hello$|^hey$',  # Just greetings
        ]
        
        for pattern in non_support_patterns:
            if re.match(pattern, query.strip()):
                return False, 0.1, "Appears to be non-support content"
        
        # Quick decision for obvious support queries
        if has_support_keyword or has_question:
            return True, 0.9, "Contains support keywords/questions"
        
        # Use AI classifier for ambiguous cases
        if self.classifier:
            try:
                result = self.classifier(
                    query,
                    candidate_labels=["customer support query", "general conversation", "random topic"],
                    multi_label=False
                )
                
                top_label = result['labels'][0]
                confidence = result['scores'][0]
                
                if top_label == "customer support query" and confidence > 0.6:
                    return True, confidence, "AI classified as support query"
                else:
                    return False, 1 - confidence, f"AI classified as: {top_label}"
                    
            except Exception as e:
                print(f"⚠️ Classifier error: {e}")
        
        # Default: allow if it's not obviously wrong
        return True, 0.5, "Unclear - allowing with low confidence"
    
    def classify_intent(self, query):
        """
        Classify the intent/category of the query
        Returns: (category, confidence)
        """
        
        if not self.classifier:
            return "general_inquiry", 0.5
        
        try:
            result = self.classifier(
                query,
                candidate_labels=[
                    "refund request",
                    "technical issue", 
                    "order cancellation",
                    "product inquiry",
                    "billing question",
                    "shipping tracking",
                    "account help",
                    "general question"
                ],
                multi_label=False
            )
            
            return result['labels'][0], result['scores'][0]
            
        except Exception as e:
            print(f"⚠️ Classification error: {e}")
            return "general_inquiry", 0.5
    
    def analyze_sentiment(self, query):
        """
        Analyze sentiment of the query
        Returns: (sentiment, score)
        """
        
        if not self.sentiment_analyzer:
            return "NEUTRAL", 0.5
        
        try:
            result = self.sentiment_analyzer(query)[0]
            return result['label'], result['score']
        except Exception as e:
            print(f"⚠️ Sentiment analysis error: {e}")
            return "NEUTRAL", 0.5
    
    def calculate_urgency(self, query, sentiment, sentiment_score):
        """
        Calculate urgency level based on content and sentiment
        Returns: (urgency_level, score)
        """
        
        query_lower = query.lower()
        
        # High urgency keywords
        urgent_keywords = [
            'urgent', 'emergency', 'immediately', 'asap', 'critical',
            'broken', 'not working', 'cant', "can't", 'stuck', 'blocked',
            'charged twice', 'wrong charge', 'unauthorized', 'fraud'
        ]
        
        # Frustration indicators
        frustration_keywords = [
            'terrible', 'worst', 'horrible', 'awful', 'disappointed',
            'angry', 'frustrated', 'unacceptable', 'manager', 'complaint'
        ]
        
        urgency_score = 0.3  # Base urgency
        
        # Check for urgent keywords
        if any(keyword in query_lower for keyword in urgent_keywords):
            urgency_score += 0.3
        
        # Check for frustration
        if any(keyword in query_lower for keyword in frustration_keywords):
            urgency_score += 0.2
        
        # Factor in sentiment
        if sentiment == "NEGATIVE" and sentiment_score > 0.8:
            urgency_score += 0.2
        
        # Determine level
        if urgency_score >= 0.7:
            return "HIGH", urgency_score
        elif urgency_score >= 0.5:
            return "MEDIUM", urgency_score
        else:
            return "LOW", urgency_score
    
    def analyze_query(self, query):
        """
        Complete analysis of a customer query
        Returns dictionary with all analysis results
        """
        
        print(f"\n🧠 Analyzing query: '{query[:50]}...'")
        
        # Step 1: Check if support-related
        is_support, support_conf, support_reason = self.is_support_related(query)
        
        if not is_support:
            print(f"⚠️ Not support-related: {support_reason}")
            return {
                'is_valid': False,
                'reason': support_reason,
                'confidence': support_conf,
                'intent': None,
                'sentiment': None,
                'urgency': None,
                'should_process': False
            }
        
        # Step 2: Classify intent
        intent, intent_conf = self.classify_intent(query)
        print(f"✅ Intent: {intent} ({intent_conf:.2%})")
        
        # Step 3: Analyze sentiment  
        sentiment, sentiment_score = self.analyze_sentiment(query)
        print(f"✅ Sentiment: {sentiment} ({sentiment_score:.2%})")
        
        # Step 4: Calculate urgency
        urgency, urgency_score = self.calculate_urgency(query, sentiment, sentiment_score)
        print(f"✅ Urgency: {urgency} ({urgency_score:.2%})")
        
        # Determine if should process
        should_process = is_support and intent_conf > 0.4
        
        return {
            'is_valid': is_support,
            'reason': support_reason,
            'confidence': support_conf,
            'intent': intent,
            'intent_confidence': intent_conf,
            'sentiment': sentiment,
            'sentiment_score': sentiment_score,
            'urgency': urgency,
            'urgency_score': urgency_score,
            'should_process': should_process
        }


def test_intelligence_layer():
    """Test the intelligence layer"""
    
    print("="*60)
    print("🧪 TESTING INTELLIGENCE LAYER")
    print("="*60 + "\n")
    
    intel = IntelligenceLayer()
    
    # Test queries
    test_queries = [
        "I want a refund for my broken product",  # Valid support
        "Inception",  # Movie name (invalid)
        "Hello",  # Just greeting (invalid)
        "My order hasn't arrived and I'm very frustrated",  # Valid, urgent
        "How do I track my shipment?",  # Valid, low urgency
        "123456",  # Just numbers (invalid)
        "This service is terrible! Cancel my subscription now!",  # Valid, high urgency
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*60}")
        print(f"TEST {i}: '{query}'")
        print('='*60)
        
        result = intel.analyze_query(query)
        
        print(f"\n📊 Results:")
        print(f"   Valid Support Query: {'✅ YES' if result['is_valid'] else '❌ NO'}")
        print(f"   Reason: {result['reason']}")
        
        if result['is_valid']:
            print(f"   Intent: {result['intent']} ({result['intent_confidence']:.2%})")
            print(f"   Sentiment: {result['sentiment']} ({result['sentiment_score']:.2%})")
            print(f"   Urgency: {result['urgency']} ({result['urgency_score']:.2%})")
            print(f"   Should Process: {'✅ YES' if result['should_process'] else '⚠️ REVIEW'}")


if __name__ == "__main__":
    test_intelligence_layer()
