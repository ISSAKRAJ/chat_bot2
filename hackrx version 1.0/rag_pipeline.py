import os
import fitz  # PyMuPDF
import re
import json
import time
from typing import Dict, Any, Optional
from langchain_perplexity import ChatPerplexity
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Document processing setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENT_PATH = os.path.join(BASE_DIR, "docs", "sample_policy.pdf")

def extract_document_content(file_path: str) -> str:
    """
    Extract and preprocess content from PDF documents.
    Supports PDFs as specified in HackRx requirements.
    """
    try:
        doc = fitz.open(file_path)
        content_blocks = []
        
        for page_num, page in enumerate(doc, 1):
            text = page.get_text()
            if text.strip():
                # Structure content with page references for clause mapping
                content_blocks.append(f"PAGE {page_num}:\n{text.strip()}")
        
        doc.close()
        
        # Create structured document for semantic understanding
        full_content = "\n\n".join(content_blocks)
        
        # Clean and normalize text for better LLM processing
        cleaned_content = re.sub(r'\n\s*\n\s*\n', '\n\n', full_content)
        cleaned_content = re.sub(r'[^\w\s\.,;:()"\'-/\n]', '', cleaned_content)
        
        return cleaned_content.strip()
        
    except Exception as e:
        raise FileNotFoundError(f"Failed to process document: {e}")

# Load document content at startup
DOCUMENT_CONTENT = extract_document_content(DOCUMENT_PATH)

class HackRxLLMProcessor:
    """
    HackRx 6.0 LLM Document Processing System
    
    Implements the complete pipeline:
    1. Query parsing and structuring
    2. Semantic retrieval from documents
    3. Decision evaluation based on retrieved clauses
    4. Structured JSON response generation
    """
    
    def __init__(self):
        """Initialize the LLM processor with optimal settings."""
        self.llm = ChatPerplexity(
            api_key=os.getenv("PERPLEXITY_API_KEY"),
            model="sonar-pro",      # High accuracy model for HackRx
            temperature=0.1,        # Low temperature for consistent decisions
            max_tokens=300,         # Sufficient for structured responses
            top_p=0.9,
        )
        
        # Query processing cache
        self.query_cache = {}
        
        # Key extraction patterns for structured parsing
        self.extraction_patterns = {
            'age': r'(\d+)[-\s]?(?:year|yr|y)(?:s)?[-\s]?(?:old)?',
            'procedure': r'(surgery|treatment|procedure|operation)',
            'location': r'(mumbai|delhi|pune|bangalore|chennai|hyderabad|kolkata|ahmedabad)',
            'policy_duration': r'(\d+)[-\s]?(?:month|yr|year)(?:s)?[-\s]?(?:old|policy)'
        }
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """
        Main processing function implementing HackRx requirements.
        
        Args:
            query: Natural language query (e.g., "46-year-old male, knee surgery in Pune")
            
        Returns:
            Structured JSON response with Decision, Amount, and Justification
        """
        
        # Check cache for performance optimization
        cache_key = query.lower().strip()
        if cache_key in self.query_cache:
            return self.query_cache[cache_key]
        
        try:
            # Step 1: Parse and structure the query
            structured_query = self._parse_query(query)
            
            # Step 2: Retrieve relevant clauses using semantic understanding
            relevant_clauses = self._retrieve_relevant_clauses(structured_query, query)
            
            # Step 3: Evaluate decision based on retrieved information
            decision_result = self._evaluate_decision(structured_query, relevant_clauses, query)
            
            # Step 4: Generate structured JSON response
            response = self._generate_structured_response(decision_result, relevant_clauses)
            
            # Cache successful responses
            self.query_cache[cache_key] = response
            
            return response
            
        except Exception as e:
            return self._generate_error_response(str(e))
    
    def _parse_query(self, query: str) -> Dict[str, Any]:
        """
        Parse and structure the query to identify key details.
        
        Extracts: age, procedure, location, policy duration, etc.
        """
        structured = {
            'raw_query': query,
            'extracted_entities': {},
            'query_type': 'coverage_inquiry'
        }
        
        query_lower = query.lower()
        
        # Extract age
        age_match = re.search(self.extraction_patterns['age'], query_lower)
        if age_match:
            structured['extracted_entities']['age'] = int(age_match.group(1))
        
        # Extract procedure/treatment type
        if 'surgery' in query_lower:
            if 'knee' in query_lower:
                structured['extracted_entities']['procedure'] = 'knee_surgery'
            else:
                structured['extracted_entities']['procedure'] = 'surgery'
        elif 'treatment' in query_lower:
            structured['extracted_entities']['procedure'] = 'treatment'
        
        # Extract location
        location_match = re.search(self.extraction_patterns['location'], query_lower)
        if location_match:
            structured['extracted_entities']['location'] = location_match.group(1).title()
        
        # Extract policy duration
        duration_match = re.search(self.extraction_patterns['policy_duration'], query_lower)
        if duration_match:
            structured['extracted_entities']['policy_duration'] = int(duration_match.group(1))
        
        return structured
    
    def _retrieve_relevant_clauses(self, structured_query: Dict, original_query: str) -> Dict[str, Any]:
        """
        Search and retrieve relevant clauses using semantic understanding.
        
        Uses LLM for semantic matching rather than simple keyword matching.
        """
        
        retrieval_prompt = f"""
You are an expert document analyst. Analyze the insurance policy document and identify the most relevant clauses for this query.

DOCUMENT CONTENT:
\"\"\"
{DOCUMENT_CONTENT}
\"\"\"

QUERY ANALYSIS:
- Original Query: {original_query}
- Extracted Entities: {structured_query.get('extracted_entities', {})}

TASK: Find and extract the specific clauses, sections, or rules that are relevant to determining coverage for this query.

Focus on:
1. Coverage eligibility rules
2. Exclusions or limitations
3. Waiting periods
4. Geographic coverage
5. Age-related provisions

Return the relevant clauses with their exact page/section references."""

        response = self.llm.invoke([
            ("system", "You are a precise document analyst. Extract only the most relevant policy clauses with exact references."),
            ("user", retrieval_prompt)
        ])
        
        return {
            'retrieved_content': response.content.strip(),
            'confidence_score': 'high',
            'source_references': self._extract_references(response.content)
        }
    
    def _evaluate_decision(self, structured_query: Dict, relevant_clauses: Dict, original_query: str) -> Dict[str, Any]:
        """
        Evaluate the retrieved information to determine the correct decision.
        
        Applies business logic based on policy clauses.
        """
        
        evaluation_prompt = f"""
You are an insurance claims expert. Based on the policy clauses and query details, make a coverage determination.

POLICY CLAUSES:
{relevant_clauses['retrieved_content']}

QUERY DETAILS:
- Original Query: {original_query}
- Parsed Information: {structured_query.get('extracted_entities', {})}

EVALUATION CRITERIA:
1. Is the procedure/treatment covered under the policy?
2. Does the policyholder meet age requirements?
3. Are there any waiting period restrictions?
4. Is the location covered?
5. Are there any applicable exclusions?

Based on your analysis, determine:
- DECISION: "approved", "rejected", or "requires_verification"
- COVERAGE_AMOUNT: numerical amount if applicable (or null)
- PRIMARY_REASON: main justification for the decision

Provide your determination in a clear, structured format."""

        response = self.llm.invoke([
            ("system", "You are an expert insurance evaluator. Make precise coverage determinations based on policy terms."),
            ("user", evaluation_prompt)
        ])
        
        return {
            'evaluation_result': response.content.strip(),
            'decision_confidence': 'high',
            'processing_timestamp': time.time()
        }
    
    def _generate_structured_response(self, decision_result: Dict, relevant_clauses: Dict) -> Dict[str, Any]:
        """
        Generate the final structured JSON response as per HackRx requirements.
        """
        
        # Extract decision components from evaluation
        evaluation_text = decision_result['evaluation_result'].lower()
        
        # Determine decision
        if 'approved' in evaluation_text or 'covered' in evaluation_text or 'yes' in evaluation_text:
            decision = "approved"
        elif 'rejected' in evaluation_text or 'not covered' in evaluation_text or 'excluded' in evaluation_text:
            decision = "rejected"
        else:
            decision = "requires_verification"
        
        # Extract amount if mentioned
        amount = None
        amount_patterns = [r'amount:?\s*(\d+)', r'coverage:?\s*(\d+)', r'limit:?\s*(\d+)']
        for pattern in amount_patterns:
            match = re.search(pattern, evaluation_text)
            if match:
                amount = int(match.group(1))
                break
        
        # Generate structured response
        structured_response = {
            "Decision": decision,
            "Amount": amount,
            "Justification": {
                "clause_reference": self._extract_primary_clause(relevant_clauses['retrieved_content']),
                "explanation": self._generate_explanation(decision_result['evaluation_result']),
                "confidence_level": "high",
                "source_pages": relevant_clauses.get('source_references', [])
            }
        }
        
        return structured_response
    
    def _extract_references(self, content: str) -> list:
        """Extract page/section references from retrieved content."""
        references = re.findall(r'PAGE (\d+)', content, re.IGNORECASE)
        section_refs = re.findall(r'SECTION (\d+(?:\.\d+)?)', content, re.IGNORECASE)
        return list(set(references + section_refs))
    
    def _extract_primary_clause(self, content: str) -> str:
        """Extract the primary clause reference for justification."""
        # Look for the first substantial clause mentioned
        lines = content.split('\n')
        for line in lines:
            if len(line.strip()) > 50 and ('coverage' in line.lower() or 'eligible' in line.lower()):
                return line.strip()[:100] + "..."
        return "Policy terms and conditions as documented"
    
    def _generate_explanation(self, evaluation_result: str) -> str:
        """Generate a concise explanation for the decision."""
        lines = evaluation_result.split('\n')
        for line in lines:
            if 'reason' in line.lower() or 'because' in line.lower() or 'justification' in line.lower():
                return line.strip()
        return "Decision based on policy terms and coverage criteria"
    
    def _generate_error_response(self, error_message: str) -> Dict[str, Any]:
        """Generate error response in HackRx format."""
        return {
            "Decision": "error",
            "Amount": None,
            "Justification": {
                "clause_reference": "System Error",
                "explanation": f"Processing error: {error_message}",
                "confidence_level": "low",
                "source_pages": []
            }
        }
    
    def run(self, query: str) -> str:
        """
        Simplified interface for Streamlit integration.
        Returns formatted response for display.
        """
        result = self.process_query(query)
        
        # For simple queries, return direct answer
        if result["Decision"] == "approved":
            return "Yes, this is covered under the policy."
        elif result["Decision"] == "rejected":
            return "No, this is not covered under the policy."
        else:
            return json.dumps(result, indent=2)

def get_qa_chain() -> HackRxLLMProcessor:
    """Factory function for Streamlit integration."""
    return HackRxLLMProcessor()

# Testing function for HackRx evaluation
def test_hackrx_system():
    """Test the system with official HackRx examples."""
    processor = HackRxLLMProcessor()
    
    test_cases = [
        "46-year-old male, knee surgery in Pune, 3-month-old insurance policy",
        "30F, dental treatment, Mumbai, 2-year policy",
        "55M, heart surgery, Delhi, 6-month policy",
        "25-year-old female, maternity benefits, Bangalore"
    ]
    
    print("=== HackRx 6.0 System Testing ===\n")
    
    for i, query in enumerate(test_cases, 1):
        print(f"Test Case {i}:")
        print(f"Input: {query}")
        
        result = processor.process_query(query)
        print(f"Output: {json.dumps(result, indent=2)}")
        print("-" * 60)
    
    return True

if __name__ == "__main__":
    # Run system test
    test_hackrx_system()
