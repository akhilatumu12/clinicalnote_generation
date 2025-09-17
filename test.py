import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ----------------- Load Model -----------------
@st.cache_resource
def load_model():
    MODEL_NAME = "google/flan-t5-small"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    return tokenizer, model

tokenizer, model = load_model()

# ----------------- Generator -----------------
def generate_clinical_note(patient_info):
    prompt = f"""
You are a doctor. Write a professional clinical note in sentences (avoid bullet points, lists, or raw repetition). 
Keep it short, clear, and medically accurate.

Patient Information:
{patient_info}

Clinical Note:
"""
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(
        **inputs, 
        max_length=250, 
        num_beams=5, 
        early_stopping=True, 
        temperature=0.7, 
        top_p=0.9
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)


# ----------------- Session State -----------------
if "generated" not in st.session_state:
    st.session_state.generated = False
if "note" not in st.session_state:
    st.session_state.note = ""

# ----------------- CSS for Both States -----------------
def inject_css(generated):
    if not generated:
        # BEFORE generation (light UI)
        st.markdown(
            """
            <style>
            .stApp {
                background: linear-gradient(135deg, #E8F6F3, #D6EAF8);
                background-attachment: fixed;
            }
            h1 {
                color: #1F618D !important;
                text-align: center !important;
                font-size: 38px !important;
            }
            div.stButton > button {
                background-color: #28B463 !important;
                color: white !important;
                font-size: 18px !important;
                font-weight: bold !important;
                border-radius: 10px !important;
                padding: 12px 28px !important;
                border: none !important;
                transition: 0.3s;
            }
            div.stButton > button:hover {
                background-color: #1D8348 !important;
                transform: scale(1.05);
            }
            </style>
            """, unsafe_allow_html=True
        )
    else:
        # AFTER generation (thick background + professional note display)
        st.markdown(
            """
            <style>
            .stApp {
                background: linear-gradient(160deg, #87CEEB, #B2EBF2);
                background-attachment: fixed;
                color: white !important;
            }
            h1, h2, h3, label, .stMarkdown {
                color: #F7F9F9 !important;
            }
            .note-box {
                background: #FDFEFE;
                color: black !important;
                padding: 20px;
                border-radius: 12px;
                box-shadow: 0px 4px 15px rgba(0,0,0,0.3);
                margin-top: 20px;
            }
            </style>
            """, unsafe_allow_html=True
        )

# Inject CSS based on state
inject_css(st.session_state.generated)

# ----------------- UI -----------------
if not st.session_state.generated:
    # BEFORE GENERATING NOTE
    st.title("🩺 AI-Powered Clinical Note Generator")
    st.write("Provide patient details below to generate a **well-structured clinical note** automatically.")

    with st.form("note_form"):
        st.markdown("### 📋 Patient Information")
        
        age_gender = st.text_input("👤 Age & Gender", placeholder="e.g., 45-year-old Male")
        complaint = st.text_area("🩺 Chief Complaint", placeholder="e.g., Cough, Fever, Shortness of breath")
        diagnosis = st.text_input("🔍 Diagnosis", placeholder="e.g., Pneumonia")
        labs = st.text_area("🧪 Lab Results", placeholder="e.g., WBC 15.2 K/uL, CRP 30 mg/L")
        treatment = st.text_area("💊 Treatment", placeholder="e.g., Antibiotics, Paracetamol")
        plan = st.text_area("🗒️ Plan", placeholder="e.g., Continue antibiotics, monitor vitals")

        submit = st.form_submit_button("✨ Generate Clinical Note")

    if submit:
        patient_data = f"""
        Patient: {age_gender}
        Chief Complaint: {complaint}
        Diagnosis: {diagnosis}
        Lab Results: {labs}
        Treatment: {treatment}
        Plan: {plan}
        """
        with st.spinner("📝 Generating Clinical Note... Please wait"):
            st.session_state.note = generate_clinical_note(patient_data)
            st.session_state.generated = True
            st.rerun()

else:
    # AFTER GENERATING NOTE
    st.title("✅ Generated Clinical Note")
    st.markdown("<div class='note-box'>" + st.session_state.note + "</div>", unsafe_allow_html=True)
    st.caption("⚠️ Disclaimer: This is an AI-generated note and should not replace professional medical judgment.")

    # Option to regenerate
    if st.button("🔄 Create Another Note"):
        st.session_state.generated = False
        st.session_state.note = ""
        st.rerun()
