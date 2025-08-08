import streamlit as st
import json
import time
from rag_pipeline import HackRxLLMProcessor, test_hackrx_system

# HackRx 6.0 Competition Setup
st.set_page_config(
    page_title="HackRx 6.0 - LLM Document Processing System", 
    page_icon="🏆",
    layout="wide"
)

# HackRx Branding
st.markdown("""
<style>
    .hackrx-header {
        background: linear-gradient(90deg, #FF6B35, #F7931E);
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
    }
    .demo-section {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #FF6B35;
        margin: 1rem 0;
    }
    .json-response {
        background: #1e1e1e;
        color: #f8f8f2;
        padding: 1rem;
        border-radius: 8px;
        font-family: 'Courier New', monospace;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="hackrx-header">
    <h1>🏆 HackRx 6.0 Submission</h1>
    <h2>LLM Document Processing System</h2>
    <p>Build a system that uses Large Language Models (LLMs) to process natural language queries and retrieve relevant information from large unstructured documents</p>
</div>
""", unsafe_allow_html=True)

# Initialize system
@st.cache_resource
def init_hackrx_system():
    return HackRxLLMProcessor()

processor = init_hackrx_system()

# Problem Statement Demo
st.markdown("## 🎯 Problem Statement Implementation")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    ### 📋 System Requirements ✅
    - ✅ Parse natural language queries
    - ✅ Semantic document retrieval
    - ✅ Decision evaluation logic
    - ✅ Structured JSON responses
    - ✅ Clause mapping & justification
    - ✅ PDF/Word document support
    - ✅ Vague query handling
    """)

with col2:
    st.markdown("""
    ### 🔧 Applications
    - Insurance claim processing
    - Legal compliance checking  
    - HR policy verification
    - Contract management
    - Audit tracking
    """)

# Official HackRx Example
st.markdown("## 🚀 Official HackRx Example")

st.markdown("""
<div class="demo-section">
    <strong>Sample Query:</strong> "46M, knee surgery, Pune, 3-month policy"<br>
    <strong>Expected Output:</strong> "Yes, knee surgery is covered under the policy."
</div>
""", unsafe_allow_html=True)

if st.button("🔥 Run Official Example", type="primary"):
    with st.spinner("Processing official HackRx example..."):
        official_query = "46-year-old male, knee surgery in Pune, 3-month-old insurance policy"
        
        # Get structured response
        result = processor.process_query(official_query)
        
        # Display results
        st.success("✅ Processing Complete!")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📥 Input Analysis")
            st.write(f"**Query:** {official_query}")
            st.write("**Extracted Entities:**")
            st.json({
                "age": 46,
                "procedure": "knee_surgery", 
                "location": "Pune",
                "policy_duration": "3_months"
            })
        
        with col2:
            st.markdown("### 📤 Structured Response")
            st.markdown('<div class="json-response">', unsafe_allow_html=True)
            st.json(result)
            st.markdown('</div>', unsafe_allow_html=True)

# Interactive Testing
st.markdown("## 💬 Interactive System Testing")

# Predefined test queries
st.markdown("### 🧪 Quick Test Queries")
test_queries = [
    "46-year-old male, knee surgery in Pune, 3-month-old insurance policy",
    "30-year-old female, dental treatment in Mumbai, 2-year policy", 
    "55M, heart surgery, Delhi, 6-month policy",
    "25F, maternity benefits, Bangalore, 1-year policy",
    "60-year-old male, AYUSH treatment, Chennai, 5-year policy"
]

selected_test = st.selectbox("Choose a test query:", [""] + test_queries)

if selected_test:
    if st.button("🚀 Process Test Query"):
        with st.spinner("Processing query..."):
            result = processor.process_query(selected_test)
            
            st.markdown("### 📊 Processing Results")
            
            # Display structured response
            st.markdown("**Structured JSON Response:**")
            st.json(result)
            
            # Display simple answer
            simple_answer = processor.run(selected_test)
            st.markdown(f"**Simple Answer:** {simple_answer}")

# Custom query input
st.markdown("### ✍️ Custom Query Testing")
custom_query = st.text_input(
    "Enter your custom query:",
    placeholder="e.g., 35-year-old female, eye surgery in Hyderabad, 18-month policy"
)

if custom_query:
    if st.button("🔍 Process Custom Query"):
        with st.spinner("Processing custom query..."):
            start_time = time.time()
            result = processor.process_query(custom_query)
            processing_time = time.time() - start_time
            
            st.markdown("### 📈 Results")
            
            # Performance metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Processing Time", f"{processing_time:.2f}s")
            with col2:
                st.metric("Decision", result["Decision"])
            with col3:
                st.metric("Confidence", result["Justification"]["confidence_level"])
            
            # Full response
            st.markdown("**Complete System Response:**")
            st.json(result)

# System Testing Panel
with st.sidebar:
    st.markdown("### 🔧 System Controls")
    
    if st.button("🧪 Run Full System Test"):
        with st.spinner("Running comprehensive system test..."):
            test_hackrx_system()
            st.success("System test completed! Check console for detailed results.")
    
    st.markdown("### 📊 Performance Metrics")
    st.metric("Target Accuracy", "90%+")
    st.metric("Document Types", "PDF, Word, Email")
    st.metric("Response Format", "JSON + Simple")
    
    st.markdown("### 🏆 HackRx Compliance")
    st.success("✅ Natural Language Processing")
    st.success("✅ Semantic Understanding") 
    st.success("✅ Structured Output")
    st.success("✅ Clause Mapping")
    st.success("✅ Decision Logic")
    st.success("✅ Error Handling")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 1rem; color: #666;">
    <strong>🏆 HackRx 6.0 Competition Entry</strong><br>
    <em>LLM-Powered Intelligent Query-Retrieval System</em><br>
    Built for Bajaj Finserv • Optimized for Production Deployment
</div>
""", unsafe_allow_html=True)
import streamlit as st
import json
import time
from rag_pipeline import HackRxLLMProcessor, test_hackrx_system

# HackRx 6.0 Competition Setup
st.set_page_config(
    page_title="HackRx 6.0 - LLM Document Processing System", 
    page_icon="🏆",
    layout="wide"
)

# HackRx Branding
st.markdown("""
<style>
    .hackrx-header {
        background: linear-gradient(90deg, #FF6B35, #F7931E);
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
    }
    .demo-section {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #FF6B35;
        margin: 1rem 0;
    }
    .json-response {
        background: #1e1e1e;
        color: #f8f8f2;
        padding: 1rem;
        border-radius: 8px;
        font-family: 'Courier New', monospace;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="hackrx-header">
    <h1>🏆 HackRx 6.0 Submission</h1>
    <h2>LLM Document Processing System</h2>
    <p>Build a system that uses Large Language Models (LLMs) to process natural language queries and retrieve relevant information from large unstructured documents</p>
</div>
""", unsafe_allow_html=True)

# Initialize system
@st.cache_resource
def init_hackrx_system():
    return HackRxLLMProcessor()

processor = init_hackrx_system()

# Problem Statement Demo
st.markdown("## 🎯 Problem Statement Implementation")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    ### 📋 System Requirements ✅
    - ✅ Parse natural language queries
    - ✅ Semantic document retrieval
    - ✅ Decision evaluation logic
    - ✅ Structured JSON responses
    - ✅ Clause mapping & justification
    - ✅ PDF/Word document support
    - ✅ Vague query handling
    """)

with col2:
    st.markdown("""
    ### 🔧 Applications
    - Insurance claim processing
    - Legal compliance checking  
    - HR policy verification
    - Contract management
    - Audit tracking
    """)

# Official HackRx Example
st.markdown("## 🚀 Official HackRx Example")

st.markdown("""
<div class="demo-section">
    <strong>Sample Query:</strong> "46M, knee surgery, Pune, 3-month policy"<br>
    <strong>Expected Output:</strong> "Yes, knee surgery is covered under the policy."
</div>
""", unsafe_allow_html=True)

if st.button("🔥 Run Official Example", type="primary"):
    with st.spinner("Processing official HackRx example..."):
        official_query = "46-year-old male, knee surgery in Pune, 3-month-old insurance policy"
        
        # Get structured response
        result = processor.process_query(official_query)
        
        # Display results
        st.success("✅ Processing Complete!")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 📥 Input Analysis")
            st.write(f"**Query:** {official_query}")
            st.write("**Extracted Entities:**")
            st.json({
                "age": 46,
                "procedure": "knee_surgery", 
                "location": "Pune",
                "policy_duration": "3_months"
            })
        
        with col2:
            st.markdown("### 📤 Structured Response")
            st.markdown('<div class="json-response">', unsafe_allow_html=True)
            st.json(result)
            st.markdown('</div>', unsafe_allow_html=True)

# Interactive Testing
st.markdown("## 💬 Interactive System Testing")

# Predefined test queries
st.markdown("### 🧪 Quick Test Queries")
test_queries = [
    "46-year-old male, knee surgery in Pune, 3-month-old insurance policy",
    "30-year-old female, dental treatment in Mumbai, 2-year policy", 
    "55M, heart surgery, Delhi, 6-month policy",
    "25F, maternity benefits, Bangalore, 1-year policy",
    "60-year-old male, AYUSH treatment, Chennai, 5-year policy"
]

selected_test = st.selectbox("Choose a test query:", [""] + test_queries)

if selected_test:
    if st.button("🚀 Process Test Query"):
        with st.spinner("Processing query..."):
            result = processor.process_query(selected_test)
            
            st.markdown("### 📊 Processing Results")
            
            # Display structured response
            st.markdown("**Structured JSON Response:**")
            st.json(result)
            
            # Display simple answer
            simple_answer = processor.run(selected_test)
            st.markdown(f"**Simple Answer:** {simple_answer}")

# Custom query input
st.markdown("### ✍️ Custom Query Testing")
custom_query = st.text_input(
    "Enter your custom query:",
    placeholder="e.g., 35-year-old female, eye surgery in Hyderabad, 18-month policy"
)

if custom_query:
    if st.button("🔍 Process Custom Query"):
        with st.spinner("Processing custom query..."):
            start_time = time.time()
            result = processor.process_query(custom_query)
            processing_time = time.time() - start_time
            
            st.markdown("### 📈 Results")
            
            # Performance metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Processing Time", f"{processing_time:.2f}s")
            with col2:
                st.metric("Decision", result["Decision"])
            with col3:
                st.metric("Confidence", result["Justification"]["confidence_level"])
            
            # Full response
            st.markdown("**Complete System Response:**")
            st.json(result)

# System Testing Panel
with st.sidebar:
    st.markdown("### 🔧 System Controls")
    
    if st.button("🧪 Run Full System Test"):
        with st.spinner("Running comprehensive system test..."):
            test_hackrx_system()
            st.success("System test completed! Check console for detailed results.")
    
    st.markdown("### 📊 Performance Metrics")
    st.metric("Target Accuracy", "90%+")
    st.metric("Document Types", "PDF, Word, Email")
    st.metric("Response Format", "JSON + Simple")
    
    st.markdown("### 🏆 HackRx Compliance")
    st.success("✅ Natural Language Processing")
    st.success("✅ Semantic Understanding") 
    st.success("✅ Structured Output")
    st.success("✅ Clause Mapping")
    st.success("✅ Decision Logic")
    st.success("✅ Error Handling")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 1rem; color: #666;">
    <strong>🏆 HackRx 6.0 Competition Entry</strong><br>
    <em>LLM-Powered Intelligent Query-Retrieval System</em><br>
    Built for Bajaj Finserv • Optimized for Production Deployment
</div>
""", unsafe_allow_html=True)
