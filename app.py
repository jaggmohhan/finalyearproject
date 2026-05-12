import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import pickle
import random
import librosa
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tensorflow.keras.models import load_model
import speech_recognition as sr
from PIL import Image
from datetime import datetime
from deepface import DeepFace
from google import genai
from google.genai import types
import time
import base64
from io import BytesIO
import pandas as pd
import wave
import pyaudio

# Page configuration
st.set_page_config(
    page_title="Smart Hiring AI Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful modern UI
st.markdown("""
    <style>
    /* Main background with modern gradient */
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Glassmorphism effect for containers */
    .css-1d391kg {
        background: rgba(255, 255, 255, 0.7);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 25px;
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.18);
    }
    
    /* Text colors for better contrast */
    .st-emotion-cache-16idsys p {
        color: #2c3e50;
    }
    
    h1, h2, h3 {
        color: #2c3e50 !important;
        font-weight: 700 !important;
    }
    
    /* Modern button styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 30px;
        padding: 14px 35px;
        font-weight: 600;
        font-size: 16px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .stButton>button:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.6);
        background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
    }
    
    /* Metric cards with modern design */
    .metric-card {
        background: rgba(255, 255, 255, 0.9);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 25px;
        margin: 15px 0;
        border: 1px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.15);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.25);
    }
    
    /* Mental health status badges */
    .status-badge {
        display: inline-block;
        padding: 15px 35px;
        border-radius: 30px;
        font-weight: 700;
        margin: 10px;
        font-size: 18px;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.15);
    }
    
    .positive-state {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
    }
    
    .anxiety-detected {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
    }
    
    .depression-detected {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        color: white;
    }
    
    .high-risk {
        background: linear-gradient(135deg, #ee0979 0%, #ff6a00 100%);
        color: white;
    }
    
    .neutral-state {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        color: #2c3e50;
    }
    
    /* Chat message styling */
    .chat-message {
        background: rgba(255, 255, 255, 0.8);
        backdrop-filter: blur(10px);
        border-radius: 20px;
        padding: 20px;
        margin: 15px 0;
        border-left: 5px solid;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s ease;
    }
    
    .chat-message:hover {
        transform: translateX(5px);
    }
    
    .user-message {
        border-left-color: #667eea;
        background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
    }
    
    .bot-message {
        border-left-color: #38ef7d;
        background: linear-gradient(135deg, rgba(17, 153, 142, 0.1) 0%, rgba(56, 239, 125, 0.1) 100%);
    }
    
    /* Input fields with modern styling */
    .stTextInput>div>div>input {
        background: rgba(255, 255, 255, 0.9);
        color: #2c3e50;
        border: 2px solid rgba(102, 126, 234, 0.3);
        border-radius: 15px;
        padding: 12px 20px;
        transition: all 0.3s ease;
    }
    
    .stTextInput>div>div>input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    .stTextArea>div>div>textarea {
        background: rgba(255, 255, 255, 0.9);
        color: #2c3e50;
        border: 2px solid rgba(102, 126, 234, 0.3);
        border-radius: 15px;
        padding: 15px 20px;
        transition: all 0.3s ease;
    }
    
    .stTextArea>div>div>textarea:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.95) 0%, rgba(255, 255, 255, 0.85) 100%);
        backdrop-filter: blur(10px);
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background: rgba(255, 255, 255, 0.6);
        border-radius: 20px;
        padding: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.8);
        border-radius: 15px;
        color: #2c3e50;
        font-weight: 600;
        padding: 12px 24px;
        transition: all 0.3s ease;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background: rgba(102, 126, 234, 0.2);
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white !important;
    }
    
    /* Progress bar styling */
    .stProgress > div > div > div > div {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Info boxes */
    .stAlert {
        background: rgba(255, 255, 255, 0.9);
        border-radius: 15px;
        border-left: 5px solid #667eea;
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background: rgba(255, 255, 255, 0.8);
        border-radius: 15px;
        padding: 20px;
        border: 2px dashed rgba(102, 126, 234, 0.3);
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'mental_health_history' not in st.session_state:
    st.session_state.mental_health_history = []
if 'mental_health_score' not in st.session_state:
    st.session_state.mental_health_score = 100
if 'is_recording' not in st.session_state:
    st.session_state.is_recording = False
if 'recorded_audio_path' not in st.session_state:
    st.session_state.recorded_audio_path = None

# Initialize Gemini API
@st.cache_resource
def initialize_gemini():
    os.environ["GOOGLE_API_KEY"] = "AIzaSyD9jv-vqO495MGI01Q8mhgbUhGkR5Qk0mM"
    return genai.Client()

# Load models
@st.cache_resource
def load_audio_model():
    try:
        model = load_model("audio_emotion.h5")
        with open("label_encoder.pkl", "rb") as f:
            encoder = pickle.load(f)
        return model, encoder
    except Exception as e:
        st.error(f"Failed to load audio model: {e}")
        return None, None

@st.cache_resource
def load_text_model():
    try:
        model_dir = "trnsformer"
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        label_map = {0: "sad", 1: "happy", 2: "love", 3: "angry", 4: "fear", 5: "surprise"}
        return model, tokenizer, device, label_map
    except Exception as e:
        st.error(f"Failed to load text model: {e}")
        return None, None, None, None

# Audio recording function
def record_audio(duration=5, sample_rate=16000):
    """Record audio using speech_recognition with microphone"""
    try:
        recognizer = sr.Recognizer()
        with sr.Microphone(sample_rate=sample_rate) as source:
            st.info("🎤 Adjusting for ambient noise... Please wait.")
            recognizer.adjust_for_ambient_noise(source, duration=1)
            st.success("Recording started! Speak now...")
            
            # Record audio
            audio_data = recognizer.listen(source, timeout=duration, phrase_time_limit=duration)
            
            # Save to temporary file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
                wav_data = audio_data.get_wav_data()
                tmp_file.write(wav_data)
                temp_path = tmp_file.name
            
            return temp_path, audio_data
    except sr.WaitTimeoutError:
        st.error("No speech detected. Please try again.")
        return None, None
    except Exception as e:
        st.error(f"Recording error: {e}")
        return None, None

# Audio processing functions
def extract_audio_features(data, sample_rate):
    mfcc = librosa.feature.mfcc(y=data, sr=sample_rate)
    return mfcc

def predict_audio_emotion(audio_path, model, encoder):
    try:
        data, sample_rate = librosa.load(audio_path, duration=2.5, offset=0.6)
        mfcc = extract_audio_features(data, sample_rate)
        mfcc = mfcc[:, :108]
        feat = np.expand_dims(mfcc, axis=0)
        feat = np.expand_dims(feat, axis=3)
        feat = np.swapaxes(feat, 1, 2)
        pred = model.predict(feat, verbose=0)
        emotion = encoder.inverse_transform(pred)[0]
        confidence = float(np.max(pred))
        return emotion[0], confidence
    except Exception as e:
        return "neutral", 0.5

# Text emotion prediction
def predict_text_emotion(text, model, tokenizer, device, label_map):
    try:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
        pred = logits.argmax(dim=-1).item()
        confidence = float(probabilities.max().item())
        emotion = label_map.get(pred, "neutral")
        return emotion, confidence
    except Exception as e:
        return "neutral", 0.5

# Image emotion prediction
def predict_image_emotion(image):
    try:
        result = DeepFace.analyze(img_path=image, actions=['emotion'], enforce_detection=False)
        if isinstance(result, list):
            result = result[0]
        emotion = result['dominant_emotion']
        confidence = result['emotion'][emotion] / 100.0
        return emotion, confidence
    except Exception as e:
        return "neutral", 0.5

# Map emotions to mental health conditions
def emotion_to_mental_health(emotion, confidence):
    """Map detected emotions to mental health conditions"""
    
    # Depression indicators
    depression_emotions = ["sad", "disgust"]
    
    # Anxiety indicators
    anxiety_emotions = ["fear", "angry"]
    
    # Positive state indicators
    positive_emotions = ["happy", "love", "calm"]
    
    if emotion in depression_emotions:
        if confidence > 0.7:
            return "Severe Depression Risk", "high-risk", -20
        elif confidence > 0.5:
            return "Depression Detected", "depression-detected", -15
        else:
            return "Mild Depression Signs", "depression-detected", -10
            
    elif emotion in anxiety_emotions:
        if confidence > 0.7:
            return "High Anxiety Risk", "high-risk", -18
        elif confidence > 0.5:
            return "Anxiety Detected", "anxiety-detected", -12
        else:
            return "Mild Anxiety Signs", "anxiety-detected", -8
            
    elif emotion in positive_emotions:
        return "Positive Mental State", "positive-state", 10
    else:
        return "Neutral State", "neutral-state", 0

# Combined multi-modal analysis
def analyze_multimodal(audio_emotion=None, audio_conf=0, text_emotion=None, text_conf=0, video_emotion=None, video_conf=0):
    """Combine multiple modalities and determine overall mental health state"""
    
    emotions = []
    confidences = []
    
    if audio_emotion:
        emotions.append(audio_emotion)
        confidences.append(audio_conf)
    if text_emotion:
        emotions.append(text_emotion)
        confidences.append(text_conf)
    if video_emotion:
        emotions.append(video_emotion)
        confidences.append(video_conf)
    
    if not emotions:
        return "Neutral State", "neutral-state", 0.5, 0
    
    # Weight by confidence and get most significant emotion
    weighted_emotions = list(zip(emotions, confidences))
    weighted_emotions.sort(key=lambda x: x[1], reverse=True)
    
    primary_emotion = weighted_emotions[0][0]
    primary_confidence = weighted_emotions[0][1]
    avg_confidence = np.mean(confidences)
    
    # Map to mental health condition
    condition, badge_class, score_change = emotion_to_mental_health(primary_emotion, primary_confidence)
    
    return condition, badge_class, avg_confidence, score_change

# Chatbot response
def get_chatbot_response(message, gemini_client, condition=None):
    try:
        prompt = f"""
        You are a compassionate AI mental health therapist. The user has shared: "{message}"
        
        {f"Detected condition: {condition}" if condition else ""}
        
        Provide empathetic, supportive guidance. Focus on anxiety and depression support.
        If signs of anxiety/depression are detected, offer evidence-based coping strategies.
        Always remind them to seek professional help if symptoms persist.
        Keep your response warm, conversational, and under 150 words.
        """
        
        response = gemini_client.models.generate_content(
            model="gemini-2.0-flash-exp",
            contents=prompt
        )
        return response.text.strip()
    except Exception as e:
        return "I'm here to listen. Could you tell me more about how you're feeling?"

# Main app
def main():
    # Header
    st.markdown("""
        <div style='text-align: center; padding: 30px 0;'>
            <h1 style='font-size: 3.5em; margin-bottom: 10px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
                🧠 Smart Hiring AI Assistant
            </h1>
            <p style='color: #5a6c7d; font-size: 1.3em; font-weight: 500;'>
                AI-Powered Depression & Anxiety Detection System
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Load models
    gemini_client = initialize_gemini()
    audio_model, audio_encoder = load_audio_model()
    text_model, text_tokenizer, text_device, text_label_map = load_text_model()
    
    # Sidebar
    with st.sidebar:
        st.markdown("<h2 style='text-align: center;'>📊 Mental Health Dashboard</h2>", unsafe_allow_html=True)
        
        # Mental health score
        score = st.session_state.mental_health_score
        score_color = "#38ef7d" if score > 70 else "#ffa500" if score > 40 else "#ff6a00"
        st.markdown(f"""
            <div class='metric-card' style='text-align: center;'>
                <h3 style='color: #5a6c7d; margin-bottom: 10px;'>Overall Well-being Score</h3>
                <h1 style='font-size: 4em; color: {score_color}; margin: 20px 0;'>{score}</h1>
                <p style='color: #7f8c8d; font-size: 0.9em;'>out of 100</p>
            </div>
        """, unsafe_allow_html=True)
        
        # Recent assessments
        if st.session_state.mental_health_history:
            st.markdown("<h3 style='margin-top: 30px;'>Recent Assessments</h3>", unsafe_allow_html=True)
            recent = st.session_state.mental_health_history[-5:]
            for item in reversed(recent):
                st.markdown(f"""
                    <div class='status-badge {item['badge_class']}' style='font-size: 12px; padding: 8px 15px;'>
                        {item['condition']}
                    </div>
                """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("<h3>About</h3>", unsafe_allow_html=True)
        st.info("This AI system analyzes your mental health through voice, text, and facial expressions to detect signs of depression and anxiety.")
        
        if st.button("Reset Session", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.mental_health_history = []
            st.session_state.mental_health_score = 100
            st.session_state.is_recording = False
            st.session_state.recorded_audio_path = None
            st.rerun()
    
    # Main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "💬 Chat Therapy", 
        "🎤 Voice Analysis", 
        "📹 Video Analysis", 
        "📝 Text Analysis",
        "🖼️ Image Analysis"
    ])
    
    # Tab 1: Chat Therapy
    with tab1:
        st.markdown("<h2>💬 Talk to Your AI Therapist</h2>", unsafe_allow_html=True)
        
        # Display chat history
        for chat in st.session_state.chat_history:
            st.markdown(f"""
                <div class='chat-message user-message'>
                    <strong style='color: #667eea;'>You:</strong> {chat['user']}
                </div>
            """, unsafe_allow_html=True)
            
            st.markdown(f"""
                <div class='chat-message bot-message'>
                    <strong style='color: #38ef7d;'>Therapist:</strong> {chat['bot']}<br>
                    <small style='color: #7f8c8d; font-size: 0.85em;'>
                        Assessment: {chat['condition']}
                    </small>
                </div>
            """, unsafe_allow_html=True)
        
        # Chat input
        user_message = st.text_input("Share your thoughts...", key="chat_input", placeholder="How are you feeling today?")
        
        if st.button("Send Message", key="send_chat"):
            if user_message and text_model:
                with st.spinner("Analyzing your message..."):
                    emotion, confidence = predict_text_emotion(
                        user_message, text_model, text_tokenizer, text_device, text_label_map
                    )
                    
                    condition, badge_class, avg_conf, score_change = analyze_multimodal(
                        text_emotion=emotion, text_conf=confidence
                    )
                    
                    st.session_state.mental_health_score = max(0, min(100, 
                        st.session_state.mental_health_score + score_change
                    ))
                    
                    bot_response = get_chatbot_response(user_message, gemini_client, condition)
                    
                    st.session_state.chat_history.append({
                        'user': user_message,
                        'bot': bot_response,
                        'condition': condition
                    })
                    
                    st.session_state.mental_health_history.append({
                        'condition': condition,
                        'badge_class': badge_class,
                        'timestamp': datetime.now()
                    })
                    
                    st.rerun()
    
    # Tab 2: Voice Analysis
    with tab2:
        st.markdown("<h2>🎤 Voice Emotion Analysis</h2>", unsafe_allow_html=True)
        st.info("Analyzes your voice tone and speech content to detect mental health indicators")
        
        voice_mode = st.radio("Select Input Mode", ["🎙️ Live Recording", "📤 Upload Audio File"], horizontal=True)
        
        col1, col2 = st.columns([1, 1])
        
        if voice_mode == "🎙️ Live Recording":
            with col1:
                st.markdown("<h3>Record Your Voice</h3>", unsafe_allow_html=True)
                st.info("Recording duration: 5 seconds")
                
                col_a, col_b = st.columns(2)
                with col_a:
                    record_button = st.button("Start Recording", key="start_recording", use_container_width=True)
                with col_b:
                    clear_button = st.button("Clear Recording", key="clear_recording", use_container_width=True)
                
                if clear_button:
                    st.session_state.recorded_audio_path = None
                    st.success("Recording cleared!")
                
                if record_button:
                    with st.spinner("Recording in progress..."):
                        audio_path, audio_data = record_audio(duration=5)
                        if audio_path:
                            st.session_state.recorded_audio_path = audio_path
                            st.success("Recording completed!")
                            st.audio(audio_path)
                
                if st.session_state.recorded_audio_path and audio_model and text_model:
                    if st.button("Analyze Recording", key="analyze_live_audio", use_container_width=True):
                        with st.spinner("Analyzing..."):
                            tmp_path = st.session_state.recorded_audio_path
                            
                            # Audio Analysis
                            audio_emotion, audio_confidence = predict_audio_emotion(tmp_path, audio_model, audio_encoder)
                            
                            # Speech-to-Text Analysis
                            text_emotion = None
                            text_confidence = 0
                            transcription = ""
                            
                            try:
                                recognizer = sr.Recognizer()
                                with sr.AudioFile(tmp_path) as source:
                                    audio_data = recognizer.record(source)
                                transcription = recognizer.recognize_google(audio_data)
                                
                                if transcription:
                                    text_emotion, text_confidence = predict_text_emotion(
                                        transcription, text_model, text_tokenizer, 
                                        text_device, text_label_map
                                    )
                            except:
                                transcription = "Could not transcribe audio"
                            
                            # Combined Analysis
                            condition, badge_class, avg_conf, score_change = analyze_multimodal(
                                audio_emotion=audio_emotion, audio_conf=audio_confidence,
                                text_emotion=text_emotion, text_conf=text_confidence
                            )
                            
                            st.session_state.mental_health_score = max(0, min(100,
                                st.session_state.mental_health_score + score_change
                            ))
                            
                            st.session_state.mental_health_history.append({
                                'condition': condition,
                                'badge_class': badge_class,
                                'timestamp': datetime.now()
                            })
                            
                            # Display results
                            with col2:
                                st.markdown("<h3>Analysis Results</h3>", unsafe_allow_html=True)
                                
                                st.markdown(f"""
                                    <div class='metric-card' style='text-align: center;'>
                                        <h3>Mental Health Assessment</h3>
                                        <div class='status-badge {badge_class}'>
                                            {condition}
                                        </div>
                                        <p style='color: #2c3e50; margin-top: 20px;'><strong>Confidence Level:</strong> {avg_conf:.1%}</p>
                                    </div>
                                """, unsafe_allow_html=True)
                                
                                if transcription and transcription != "Could not transcribe audio":
                                    st.markdown(f"""
                                        <div class='metric-card'>
                                            <h4>Transcription</h4>
                                            <p style='font-style: italic; color: #2c3e50;'>"{transcription}"</p>
                                        </div>
                                    """, unsafe_allow_html=True)
                                
                                if "Depression" in condition or "Anxiety" in condition:
                                    st.warning("⚠️ Signs of mental health concerns detected. Consider reaching out to a mental health professional.")
                                    st.info("💡 Try our Chat Therapy feature for immediate support.")
        
        else:  # Upload Audio File
            with col1:
                st.markdown("<h3>Upload Audio File</h3>", unsafe_allow_html=True)
                audio_file = st.file_uploader("Choose an audio file", type=['wav', 'mp3', 'ogg', 'm4a'], key="audio_upload")
                
                if audio_file and audio_model:
                    st.audio(audio_file)
                    
                    if st.button("Analyze Audio File", key="analyze_file_audio"):
                        with st.spinner("Analyzing audio file..."):
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                                tmp.write(audio_file.read())
                                tmp_path = tmp.name
                            
                            audio_emotion, audio_confidence = predict_audio_emotion(tmp_path, audio_model, audio_encoder)
                            
                            text_emotion = None
                            text_confidence = 0
                            transcription = ""
                            
                            if text_model:
                                try:
                                    recognizer = sr.Recognizer()
                                    with sr.AudioFile(tmp_path) as source:
                                        audio_data = recognizer.record(source)
                                    transcription = recognizer.recognize_google(audio_data)
                                    
                                    if transcription:
                                        text_emotion, text_confidence = predict_text_emotion(
                                            transcription, text_model, text_tokenizer, 
                                            text_device, text_label_map
                                        )
                                except:
                                    transcription = "Could not transcribe audio"
                            
                            condition, badge_class, avg_conf, score_change = analyze_multimodal(
                                audio_emotion=audio_emotion, audio_conf=audio_confidence,
                                text_emotion=text_emotion, text_conf=text_confidence
                            )
                            
                            os.unlink(tmp_path)
                            
                            st.session_state.mental_health_history.append({
                                'condition': condition,
                                'badge_class': badge_class,
                                'timestamp': datetime.now()
                            })
                            
                            with col2:
                                st.markdown("<h3>Analysis Results</h3>", unsafe_allow_html=True)
                                
                                st.markdown(f"""
                                    <div class='metric-card' style='text-align: center;'>
                                        <h3>Mental Health Assessment</h3>
                                        <div class='status-badge {badge_class}'>
                                            {condition}
                                        </div>
                                        <p style='color: #2c3e50; margin-top: 20px;'><strong>Confidence Level:</strong> {avg_conf:.1%}</p>
                                    </div>
                                """, unsafe_allow_html=True)
                                
                                if transcription and transcription != "Could not transcribe audio":
                                    st.markdown(f"""
                                        <div class='metric-card'>
                                            <h4>Transcription</h4>
                                            <p style='font-style: italic; color: #2c3e50;'>"{transcription}"</p>
                                        </div>
                                    """, unsafe_allow_html=True)
                                
                                if "Depression" in condition or "Anxiety" in condition:
                                    st.warning("Signs of mental health concerns detected. Consider reaching out to a mental health professional.")
    
    # Tab 3: Video Analysis
    with tab3:
        st.markdown("<h2>Video Emotion Detection</h2>", unsafe_allow_html=True)
        
        video_mode = st.radio("Select Mode", ["Real-Time Camera", "Upload Video"], horizontal=True)
        
        if video_mode == "Real-Time Camera":
            st.markdown("<h3>Real-Time Facial Analysis</h3>", unsafe_allow_html=True)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                start_video = st.button("Start Camera", key="start_camera")
                stop_video = st.button("Stop Camera", key="stop_camera")
                
                video_placeholder = st.empty()
                result_placeholder = st.empty()
            
            with col2:
                st.markdown("<h3>Live Assessment</h3>", unsafe_allow_html=True)
                stats_placeholder = st.empty()
            
            if start_video:
                cap = cv2.VideoCapture(0)
                frame_count = 0
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame = cv2.flip(frame, 1)
                    
                    if frame_count % 30 == 0:
                        try:
                            emotion, confidence = predict_image_emotion(frame)
                            condition, badge_class, _, score_change = analyze_multimodal(
                                video_emotion=emotion, video_conf=confidence
                            )
                            
                            cv2.putText(frame, f"{condition}", (10, 30),
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            
                            result_placeholder.markdown(f"""
                                <div class='metric-card'>
                                    <div class='status-badge {badge_class}' style='font-size: 14px;'>
                                        {condition}
                                    </div>
                                </div>
                            """, unsafe_allow_html=True)
                            
                            stats_placeholder.markdown(f"""
                                <div class='metric-card'>
                                    <p style='color: #2c3e50;'><strong>Frame:</strong> {frame_count}</p>
                                    <p style='color: #2c3e50;'><strong>Confidence:</strong> {confidence:.1%}</p>
                                </div>
                            """, unsafe_allow_html=True)
                            
                        except Exception as e:
                            pass
                    
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    video_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                    
                    frame_count += 1
                    
                    if stop_video:
                        break
                
                cap.release()
        
        else:  # Upload Video
            st.markdown("<h3>Upload Video for Comprehensive Analysis</h3>", unsafe_allow_html=True)
            st.info("Analyzes facial expressions, voice tone, and speech content together")
            
            video_file = st.file_uploader("Choose a video file", type=['mp4', 'avi', 'mov', 'mkv'], key="video_upload")
            
            if video_file:
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.video(video_file)
                
                with col2:
                    if st.button("Analyze Video", key="analyze_video"):
                        with st.spinner("Processing video..."):
                            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_video:
                                tmp_video.write(video_file.read())
                                video_path = tmp_video.name
                            
                            audio_path = video_path.replace('.mp4', '.wav')
                            os.system(f'ffmpeg -i {video_path} -vn -acodec pcm_s16le -ar 16000 -ac 1 {audio_path} -y 2>/dev/null')
                            
                            video_emotions = []
                            audio_emotion = None
                            audio_confidence = 0
                            text_emotion = None
                            text_confidence = 0
                            transcription = ""
                            
                            # Video Analysis
                            cap = cv2.VideoCapture(video_path)
                            frame_count = 0
                            analyzed_frames = 0
                            
                            progress_bar = st.progress(0)
                            status_text = st.empty()
                            
                            while cap.isOpened() and analyzed_frames < 10:
                                ret, frame = cap.read()
                                if not ret:
                                    break
                                
                                if frame_count % 30 == 0:
                                    try:
                                        emotion, confidence = predict_image_emotion(frame)
                                        video_emotions.append((emotion, confidence))
                                        analyzed_frames += 1
                                        progress_bar.progress(analyzed_frames / 10)
                                        status_text.text(f"Analyzing frame {analyzed_frames}/10...")
                                    except:
                                        pass
                                
                                frame_count += 1
                            
                            cap.release()
                            
                            # Audio Analysis
                            if os.path.exists(audio_path) and audio_model:
                                status_text.text("Analyzing voice tone...")
                                try:
                                    audio_emotion, audio_confidence = predict_audio_emotion(
                                        audio_path, audio_model, audio_encoder
                                    )
                                except:
                                    pass
                            
                            # Text Analysis
                            if os.path.exists(audio_path) and text_model:
                                status_text.text("Transcribing speech...")
                                try:
                                    recognizer = sr.Recognizer()
                                    with sr.AudioFile(audio_path) as source:
                                        audio_data = recognizer.record(source)
                                    transcription = recognizer.recognize_google(audio_data)
                                    
                                    if transcription:
                                        text_emotion, text_confidence = predict_text_emotion(
                                            transcription, text_model, text_tokenizer, 
                                            text_device, text_label_map
                                        )
                                except:
                                    transcription = "Could not transcribe audio"
                            
                            # Get average video emotion
                            video_emotion = None
                            video_confidence = 0
                            if video_emotions:
                                emotion_scores = {}
                                for emo, conf in video_emotions:
                                    if emo not in emotion_scores:
                                        emotion_scores[emo] = []
                                    emotion_scores[emo].append(conf)
                                
                                avg_emotions = {emo: np.mean(confs) for emo, confs in emotion_scores.items()}
                                video_emotion = max(avg_emotions, key=avg_emotions.get)
                                video_confidence = avg_emotions[video_emotion]
                            
                            # Combined Analysis
                            condition, badge_class, combined_confidence, score_change = analyze_multimodal(
                                audio_emotion=audio_emotion, audio_conf=audio_confidence,
                                text_emotion=text_emotion, text_conf=text_confidence,
                                video_emotion=video_emotion, video_conf=video_confidence
                            )
                            
                            # Cleanup
                            os.unlink(video_path)
                            if os.path.exists(audio_path):
                                os.unlink(audio_path)
                            
                            progress_bar.empty()
                            status_text.empty()
                            
                            # Update session
                            st.session_state.mental_health_score = max(0, min(100,
                                st.session_state.mental_health_score + score_change
                            ))
                            
                            st.session_state.mental_health_history.append({
                                'condition': condition,
                                'badge_class': badge_class,
                                'timestamp': datetime.now()
                            })
                            
                            # Display Results
                            st.markdown("<h3>Comprehensive Analysis Results</h3>", unsafe_allow_html=True)
                            
                            st.markdown(f"""
                                <div class='metric-card' style='text-align: center;'>
                                    <h3>Overall Mental Health Assessment</h3>
                                    <div class='status-badge {badge_class}'>
                                        {condition}
                                    </div>
                                    <p style='color: #2c3e50; margin-top: 20px;'><strong>Overall Confidence:</strong> {combined_confidence:.1%}</p>
                                </div>
                            """, unsafe_allow_html=True)
                            
                            if transcription and transcription != "Could not transcribe audio":
                                st.markdown(f"""
                                    <div class='metric-card'>
                                        <h4>Speech Transcription</h4>
                                        <p style='font-style: italic; color: #2c3e50;'>"{transcription}"</p>
                                    </div>
                                """, unsafe_allow_html=True)
                            
                            if "Depression" in condition or "Anxiety" in condition or "Risk" in condition:
                                st.error("Mental health concerns detected. Please consult with a mental health professional.")
                                st.info("Use our Chat Therapy feature for immediate support and coping strategies.")
    
    # Tab 4: Text Analysis
    with tab4:
        st.markdown("<h2>Text-Based Mental Health Analysis</h2>", unsafe_allow_html=True)
        
        text_input = st.text_area("Share your thoughts...", height=150, 
                                  placeholder="Express how you're feeling...")
        
        if st.button("Analyze Text", key="analyze_text"):
            if text_input and text_model:
                with st.spinner("Analyzing your text..."):
                    emotion, confidence = predict_text_emotion(
                        text_input, text_model, text_tokenizer, text_device, text_label_map
                    )
                    
                    condition, badge_class, avg_conf, score_change = analyze_multimodal(
                        text_emotion=emotion, text_conf=confidence
                    )
                    
                    st.session_state.mental_health_score = max(0, min(100,
                        st.session_state.mental_health_score + score_change
                    ))
                    
                    st.session_state.mental_health_history.append({
                        'condition': condition,
                        'badge_class': badge_class,
                        'timestamp': datetime.now()
                    })
                    
                    st.markdown(f"""
                        <div class='metric-card' style='text-align: center;'>
                            <h3>Mental Health Assessment</h3>
                            <div class='status-badge {badge_class}'>
                                {condition}
                            </div>
                            <p style='color: #2c3e50; margin-top: 20px;'><strong>Confidence Level:</strong> {avg_conf:.1%}</p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    if "Depression" in condition or "Anxiety" in condition:
                        st.warning("Consider using our chat therapy feature or consulting a mental health professional.")
    
    # Tab 5: Image Analysis
    with tab5:
        st.markdown("<h2>Facial Expression Analysis</h2>", unsafe_allow_html=True)
        
        image_file = st.file_uploader("Upload a photo", type=['jpg', 'jpeg', 'png'], key="image_upload")
        
        if image_file:
            col1, col2 = st.columns(2)
            
            with col1:
                image = Image.open(image_file)
                st.image(image, caption="Uploaded Image", use_container_width=True)
            
            with col2:
                if st.button("Analyze Image", key="analyze_image"):
                    with st.spinner("Analyzing facial expression..."):
                        img_array = np.array(image)
                        emotion, confidence = predict_image_emotion(img_array)
                        
                        condition, badge_class, avg_conf, score_change = analyze_multimodal(
                            video_emotion=emotion, video_conf=confidence
                        )
                        
                        st.markdown(f"""
                            <div class='metric-card' style='text-align: center;'>
                                <h3>Mental Health Assessment</h3>
                                <div class='status-badge {badge_class}'>
                                    {condition}
                                </div>
                                <p style='color: #2c3e50; margin-top: 20px;'><strong>Confidence Level:</strong> {avg_conf:.1%}</p>
                            </div>
                        """, unsafe_allow_html=True)
                        
                        st.session_state.mental_health_score = max(0, min(100,
                            st.session_state.mental_health_score + score_change
                        ))
                        
                        st.session_state.mental_health_history.append({
                            'condition': condition,
                            'badge_class': badge_class,
                            'timestamp': datetime.now()
                        })

    # Footer
    st.markdown("---")
    st.markdown("""
        <div style='text-align: center; padding: 20px;'>
            <p style='color: #7f8c8d; font-size: 1.1em;'>
                <strong>Important:</strong> This AI is a supportive screening tool, not a diagnostic instrument or replacement for professional mental health care.
            </p>
            <p style='color: #7f8c8d;'>
                If you're experiencing a mental health crisis, please contact a mental health professional or crisis helpline immediately.
            </p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()