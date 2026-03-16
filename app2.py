import os
import sys
import warnings
from dotenv import load_dotenv

load_dotenv()

# Suppress torchcodec DLL warning on Windows (non-fatal, pyannote still works)
warnings.filterwarnings("ignore", message=".*torchcodec.*")
warnings.filterwarnings("ignore", message=".*libtorchcodec.*")
os.environ["TORCHCODEC_SUPPRESS_WARNING"] = "1"

import streamlit as st
import shutil
import pickle
import gc
import json
from pyannote.audio import Model, Pipeline, Inference
import torch
import whisper
import numpy as np
from scipy.spatial.distance import cdist
import logging
import time 
import subprocess
from dataclasses import dataclass
from typing import Dict, Any, List, Optional
from pathlib import Path
from groq import Groq
from langchain_groq import ChatGroq
import warnings

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class AppConfig:
    """Application configuration container"""
    temp_dir: Path
    input_dir: Path
    output_dir: Path
    embeddings_dir: Path
    model_configs: Dict[str, Any]
    file_limits: Dict[str, int]

    @classmethod
    def create_default(cls, base_dir: Path) -> 'AppConfig':
        return cls(
            temp_dir=base_dir / "temp_segments",
            input_dir=base_dir / "input",
            output_dir=base_dir / "output",
            embeddings_dir=base_dir / "saved_embeddings",
            model_configs={
                "groq": {
                    "temperature": 0.2,
                    "max_tokens": 500,
                }
            },
            file_limits={
                "max_audio_size": 100 * 1024 * 1024,  # 100MB
                "max_segment_length": 300,  # 5 minutes
                "min_segment_length": 0.2,  # 0.1 seconds
            }
        )

class ModelManager:
    """Manages loading and cleanup of ML models"""
    def __init__(self):
        self.models = {}
        self._initialize_groq()
        
    def _initialize_groq(self):
        """Initialize GROQ models"""
        groq_api_key = os.getenv("GROQ_API_KEY")
        if groq_api_key:
            os.environ["GROQ_API_KEY"] = groq_api_key
        
        # Initialize models with appropriate prompts
        summary_prefix = """You are an expert meeting analyst. Generate a comprehensive, structured meeting summary.

The transcript includes timestamps in [MM:SS] format. Use these timestamps in your summary where relevant to reference specific discussion points.

OUTPUT FORMAT — use EXACTLY these section headers with markdown formatting:

## Meeting Overview
A 2-3 sentence summary of the meeting purpose and context. Include the approximate duration.

## Key Discussion Points
- Bullet list of the most important topics discussed, with timestamps where relevant.

## Speaker Contributions
For each speaker, summarize their key contributions:
**SpeakerName:**
- Their main points and suggestions (with timestamps for key statements).

## Decisions Taken
- Bullet list of decisions made during the meeting with timestamps.
- If no clear decisions were made, state "No explicit decisions were recorded."

## Action Items
- Use the format: **PersonName** → Task description [timestamp]
- If no action items were assigned, state "No specific action items were assigned."

## Major Focus Areas
- Bullet list of the core themes or focus areas of the meeting.

## Timeline
Brief chronological flow of the meeting:
- [MM:SS] What was discussed at this point

RULES:
1. Be accurate — only include information that was actually discussed.
2. Be concise but comprehensive — capture all important points.
3. Use professional language.
4. Attribute statements and decisions to the correct speakers.
5. Include timestamps from the transcript to anchor key points.
6. Do NOT invent or hallucinate information.

            
            Transcript: """
            
        correction_prefix = """You are an expert in correcting and improving English transcripts.
            Convert any non-English words to English, correct grammar, improve clarity, and fix
            speech-to-text errors while maintaining the speaker's intent.
            
            Transcript: """
            
        analysis_prefix = """You are an expert in semantic analysis of conversations.
            Analyze topics, sentiment, key points, action items, and technical terms.
            Return analysis in JSON format.
            
            Transcript: """
        
        # Create GROQ chat models
        self.models['summary'] = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.2,
            max_tokens=500
        )
        self.models['summary_prefix'] = summary_prefix
        
        self.models['correction'] = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.3,
            max_tokens=800
        )
        self.models['correction_prefix'] = correction_prefix
        
        self.models['analysis'] = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.2,
            max_tokens=500
        )
        self.models['analysis_prefix'] = analysis_prefix

    def get_completion(self, model_key: str, prompt: str) -> str:
        """Get completion from GROQ model with appropriate prefix"""
        prefix = self.models.get(f'{model_key}_prefix', '')
        full_prompt = f"{prefix}{prompt}"
        
        try:
            response = self.models[model_key].invoke(full_prompt)
            return response.content
        except Exception as e:
            logger.error(f"Error getting completion from {model_key}: {str(e)}")
            raise

    def load_audio_models(self):
        """Load audio processing models"""
        hf_token = os.getenv("HF_TOKEN")
        self.models['embedding'] = Model.from_pretrained(
            "pyannote/embedding",
            token=hf_token
        )
        self.models['diarization'] = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=hf_token
        )
        self.models['whisper'] = whisper.load_model("medium")
        
        # Move models to GPU if available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.models['embedding'].to(device)
        self.models['diarization'].to(device)
        
        return device

    def cleanup(self):
        """Clean up loaded models and free memory"""
        for model in self.models.values():
            if hasattr(model, 'to'):
                model.to('cpu')
        self.models.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

class AudioProcessor:
    """Handles audio file processing and transcription"""
    def __init__(self, config: AppConfig, model_manager: ModelManager):
        self.config = config
        self.model_manager = model_manager
        self._setup_directories()

    def _setup_directories(self):
        """Create necessary directories"""
        for directory in [self.config.temp_dir, self.config.input_dir, 
                         self.config.output_dir, self.config.embeddings_dir]:
            directory.mkdir(parents=True, exist_ok=True)

    def validate_audio_file(self, file) -> None:
        """Validate uploaded audio file"""
        if file.size > self.config.file_limits["max_audio_size"]:
            raise ValueError(f"File size exceeds maximum limit of {self.config.file_limits['max_audio_size']/1024/1024}MB")
        
        if not file.name.lower().endswith(('.wav', '.mp3')):
            raise ValueError("Unsupported file format. Please upload WAV or MP3 files only.")

    def split_audio(self, input_file: Path, output_file: Path, 
                   start: float, end: float) -> Path:
        """Split audio file into segments"""
        if not input_file.exists():
            raise FileNotFoundError(f"Input audio file not found: {input_file}")

        length = round(float(end - start), 6)
        start = round(float(start), 6)
        
        # Check minimum segment length
        if length < self.config.file_limits["min_segment_length"]:
            raise ValueError(f"Segment too short: {length}s")

        try:
            subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            raise RuntimeError("FFmpeg is not installed or not found in system PATH")

        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start),
            "-i", str(input_file),
            "-t", str(length),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "48000",
            "-ac", "1",
            str(output_file)
        ]

        process = subprocess.run(cmd, capture_output=True, text=True)
        
        if process.returncode != 0:
            logger.error(f"FFmpeg error: {process.stderr}")
            raise RuntimeError(f"FFmpeg failed with return code {process.returncode}")
        
        if not output_file.exists() or output_file.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg failed to create valid output file: {output_file}")
            
        return output_file

    def process_conversation(self, audio_path: Path, 
                           selected_speakers: Optional[List[str]] = None) -> List[Dict]:
        """Process conversation audio with speaker identification"""
        device = self.model_manager.load_audio_models()
        
        # Initialize inference
        inference = Inference(
            self.model_manager.models['embedding'], 
            window="whole"
        ).to(device)

        # Load speaker embeddings
        speaker_embeddings = self._load_speaker_embeddings(selected_speakers)

        # Run diarization
        diarization_result = self.model_manager.models['diarization'](str(audio_path))
        
        # Handle both legacy Annotation and new DiarizeOutput return types
        diarization_annotation = getattr(diarization_result, 'speaker_diarization', diarization_result)

        all_transcripts = []
        for segment_idx, (turn, _, _) in enumerate(diarization_annotation.itertracks(yield_label=True), 1):
            logger.info(f"Processing segment {segment_idx}...")
            
            try:
                # Process each segment
                transcript = self._process_segment(
                    audio_path, turn, segment_idx, inference, 
                    speaker_embeddings, self.model_manager.models['whisper']
                )
                if transcript:
                    all_transcripts.append(transcript)
            except Exception as e:
                logger.error(f"Error processing segment {segment_idx}: {str(e)}")

        return all_transcripts

    def _process_segment(self, audio_path, turn, segment_idx, 
                        inference, speaker_embeddings, asr_model):
        """Process individual audio segment"""
        # Check minimum segment length
        if (turn.end - turn.start) < self.config.file_limits["min_segment_length"]:
            logger.warning(f"Segment {segment_idx} too short, skipping")
            return None
            
        segment_file = self.config.temp_dir / f"segment_{segment_idx}.wav"
        
        try:
            self.split_audio(audio_path, segment_file, turn.start, turn.end)
            
            if not segment_file.exists():
                return None

            # Generate embedding and find best matching speaker
            segment_embedding = self._ensure_2d(inference(str(segment_file)))
            speaker_match = self._find_best_speaker(segment_embedding, speaker_embeddings)
            
            # Transcribe audio
            result = asr_model.transcribe(str(segment_file))
            transcript = result["text"].strip()
            
            if transcript:
                return {
                    "speaker": speaker_match["speaker"],
                    "similarity_score": speaker_match["score"],
                    "text": transcript,
                    "start_time": round(turn.start, 2),
                    "end_time": round(turn.end, 2)
                }

        finally:
            if segment_file.exists():
                segment_file.unlink()

        return None

    @staticmethod
    def _ensure_2d(embedding):
        """Ensure embedding is 2D"""
        return embedding.reshape(1, -1) if embedding.ndim == 1 else embedding

    def _find_best_speaker(self, segment_embedding, speaker_embeddings):
        """Find best matching speaker for segment"""
        distances = {
            speaker: cdist(segment_embedding, embedding, metric="cosine")[0, 0]
            for speaker, embedding in speaker_embeddings.items()
        }
        
        best_speaker = min(distances.items(), key=lambda x: x[1])
        return {
            "speaker": best_speaker[0],
            "score": round((1 - best_speaker[1]) * 100, 2)
        }

    def _load_speaker_embeddings(self, selected_speakers):
        """Load selected speaker embeddings"""
        embeddings = {}
        if not selected_speakers:
            return embeddings
            
        for speaker in selected_speakers:
            embedding_path = self.config.embeddings_dir / f"{speaker}.pkl"
            try:
                with open(embedding_path, 'rb') as f:
                    embeddings[speaker] = pickle.load(f)
                logger.info(f"Loaded embedding for speaker: {speaker}")
            except Exception as e:
                logger.error(f"Error loading embedding for {speaker}: {str(e)}")
        
        return embeddings

# (imports already at top of file)

class TranscriptProcessor:
    """Handles transcript enhancement and summarization with improved correction capabilities"""
    def __init__(self, model_manager: ModelManager):
        self.model_manager = model_manager
        self.retry_delay = 2
        self.max_retries = 3
        self.max_chunk_size = 1500  # Maximum characters per chunk for processing
        self.chunk_overlap = 200    # Overlap between chunks to maintain context
        self.max_segment_batch = 10  # Maximum segments to process in one batch

    def process_transcripts(self, transcripts: List[Dict]) -> Dict:
        """
        Process transcripts with enhanced correction capabilities and complete segment handling
        Args:
            transcripts: List of transcript segments
        Returns:
            Dict containing enhanced transcripts
        """
        # Sort transcripts by start time to ensure chronological order
        transcripts = sorted(transcripts, key=lambda x: float(x.get('start_time', 0)))
        
        # Process in smaller batches to maintain context while preventing skips
        processed_segments = []
        for i in range(0, len(transcripts), self.max_segment_batch):
            batch = transcripts[i:i + self.max_segment_batch]
            batch_text = self._format_transcripts_for_summary(batch)
            
            try:
                # Process the batch while maintaining chronological order
                correction_prompt = self._create_batch_correction_prompt(batch_text)
                corrected_batch = self._get_completion_with_retry('correction', correction_prompt)
                
                # Parse corrected batch back into individual segments
                corrected_segments = self._parse_corrected_batch(corrected_batch, batch)
                processed_segments.extend(corrected_segments)
            except Exception as e:
                logger.error(f"Error processing batch {i//self.max_segment_batch}: {str(e)}")
                # Fallback: use original segments if processing fails
                processed_segments.extend(batch)

        # Create enhanced transcripts with all segments
        enhanced_transcripts = []
        for orig_transcript, proc_segment in zip(transcripts, processed_segments):
            enhanced_transcript = {
                **orig_transcript,
                'original_text': orig_transcript['text'],
                'text': proc_segment.get('text', orig_transcript['text'])
            }
            
            try:
                # Add semantic analysis
                analysis = self._analyze_segment(enhanced_transcript['text'])
                enhanced_transcript['semantic_analysis'] = analysis
            except Exception as e:
                logger.error(f"Error in semantic analysis: {str(e)}")
                enhanced_transcript['semantic_analysis'] = self._get_default_analysis()
            
            enhanced_transcripts.append(enhanced_transcript)

        # Generate complete corrected transcript
        original_full = self._format_transcripts_for_summary(transcripts)
        corrected_full = self._format_transcripts_for_summary(enhanced_transcripts)

        return {
            'segments': enhanced_transcripts,
            'original_full_transcript': original_full,
            'corrected_full_transcript': corrected_full
        }

    def _create_batch_correction_prompt(self, batch_text: str) -> str:
        """
        Create detailed prompt for batch correction while preserving format
        """
        return f"""Correct this conversation transcript batch while maintaining EXACT same format:
        1. Keep all speaker labels and timestamps exactly as they are
        2. Translate any non-English words to English
        3. Fix grammar and speech recognition errors
        4. Improve clarity while preserving original meaning
        5. Maintain chronological order and speaker turns
        6. Keep all segments, do not skip any
        7. Preserve format: "Speaker [start_time - end_time]: text"

        Batch:
        {batch_text}a

        Return the corrected transcript in exactly the same format, preserving all speaker labels and timestamps:"""

    def _parse_corrected_batch(self, corrected_text: str, original_segments: List[Dict]) -> List[Dict]:
        """
        Parse corrected batch text back into individual segments
        """
        corrected_segments = []
        lines = corrected_text.strip().split('\n')
        
        for line, original in zip(lines, original_segments):
            try:
                # Extract text while preserving original metadata
                text_start = line.find(':')
                if text_start != -1:
                    text = line[text_start + 1:].strip()
                    corrected_segments.append({
                        'speaker': original['speaker'],
                        'start_time': original['start_time'],
                        'end_time': original['end_time'],
                        'text': text
                    })
                else:
                    # Fallback to original if parsing fails
                    corrected_segments.append(original)
            except Exception as e:
                logger.error(f"Error parsing corrected segment: {str(e)}")
                corrected_segments.append(original)
        
        return corrected_segments

    def _get_default_analysis(self) -> Dict:
        """
        Get default semantic analysis structure
        """
        return {
            "topic": "Not analyzed",
            "sentiment": "neutral",
            "key_points": [],
            "action_items": [],
            "technical_terms": []
        }

    @staticmethod
    def _format_transcripts_for_summary(transcripts: List[Dict]) -> str:
        """
        Format transcripts for summary generation with exact timestamp preservation
        """
        formatted_lines = []
        for t in transcripts:
            speaker = t.get('speaker', 'Unknown')
            text = t.get('text', 'No text available')
            start_time = f"{float(t.get('start_time', 0)):.2f}"
            end_time = f"{float(t.get('end_time', 0)):.2f}"
            formatted_lines.append(f"{speaker} [{start_time}s - {end_time}s]: {text}")
        return "\n".join(formatted_lines)

    def _analyze_segment(self, text: str) -> Dict:
        """
        Perform semantic analysis on segment
        """
        prompt = f"""Analyze this transcript segment and return a JSON with:
        1. Main topic discussed
        2. Sentiment (positive/negative/neutral)
        3. Key points made
        4. Action items (if any)
        5. Technical terms used

        Text: {text}

        Return only valid JSON:"""
        
        try:
            response = self._get_completion_with_retry('analysis', prompt)
            return json.loads(response)
        except Exception as e:
            logger.error(f"Analysis error: {str(e)}")
            return self._get_default_analysis()

    def _get_completion_with_retry(self, model_key: str, prompt: str, retries: int = 0) -> str:
        """
        Get completion from model with retry logic
        """
        try:
            return self.model_manager.get_completion(model_key, prompt)
        except Exception as e:
            if retries < self.max_retries:
                logger.warning(f"Retry {retries + 1} after error: {str(e)}")
                time.sleep(self.retry_delay * (retries + 1))
                return self._get_completion_with_retry(model_key, prompt, retries + 1)
            else:
                raise

    def generate_summary(self, transcripts: List[Dict], max_attempts: int = 3) -> str:
        """
        Generate comprehensive meeting summary
        """
        if not transcripts:
            raise ValueError("No transcripts provided for summarization")
        
        attempt = 0
        last_error = None
        
        while attempt < max_attempts:
            try:
                formatted_text = self._format_transcripts_for_summary(transcripts)
                summary_prompt = self._create_summary_prompt(formatted_text)
                summary = self._get_completion_with_retry('summary', summary_prompt)
                return summary
            except Exception as e:
                last_error = e
                attempt += 1
                if attempt < max_attempts:
                    time.sleep(self.retry_delay * attempt)
                    logger.warning(f"Retry {attempt} for summary generation after error: {str(e)}")
        
        logger.error(f"Final error generating summary: {str(last_error)}")
        raise last_error

    def _create_summary_prompt(self, text: str) -> str:
        """
        Create prompt for summary generation
        """
        return f"""Provide a comprehensive summary of this conversation, including:
        1. High-level Overview (2-3 sentences)
        2. Key Discussion Points:
           - Main topics discussed
           - Important details
        3. Decisions and Action Items:
           - Any decisions made
           - Tasks or follow-ups
        4. Notable Interactions:
           - Key exchanges between participants
           - Important questions and responses

        Conversation:
        {text}

        Please provide a structured summary following the above format."""

    def display_transcript_comparison(self, transcripts_data: Dict) -> None:
        """
        Display side-by-side comparison of original and corrected transcripts
        """
        st.subheader("Transcript Comparison")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Original Transcript**")
            st.text_area(
                "Original", 
                transcripts_data['original_full_transcript'],
                height=400,
                disabled=True,
                key="original_transcript"
            )
            
        with col2:
            st.markdown("**Corrected Transcript**")
            st.text_area(
                "Corrected",
                transcripts_data['corrected_full_transcript'],
                height=400,
                disabled=True,
                key="corrected_transcript"
            )
        
        # Verification display of all segments
        st.subheader("Segment-by-Segment Verification")
        for segment in transcripts_data['segments']:
            with st.expander(f"{segment['speaker']} [{segment['start_time']}s - {segment['end_time']}s]"):
                st.write("Original:", segment['original_text'])
                st.write("Corrected:", segment['text'])
        
        # Add download buttons with timestamps
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        col1, col2 = st.columns(2)
        
        with col1:
            st.download_button(
                label="Download Original Transcript",
                data=transcripts_data['original_full_transcript'],
                file_name=f"original_transcript_{timestamp}.txt",
                mime="text/plain",
                key="download_original"
            )
        
        with col2:
            st.download_button(
                label="Download Corrected Transcript",
                data=transcripts_data['corrected_full_transcript'],
                file_name=f"corrected_transcript_{timestamp}.txt",
                mime="text/plain",
                key="download_corrected"
            )
def auto_register_speakers(config: AppConfig, model_manager: ModelManager, audio_processor: AudioProcessor):
    """Auto-generate speaker embeddings from WAV files in the input folder"""
    input_wavs = list(config.input_dir.glob("*.wav"))
    if not input_wavs:
        return
    
    existing_speakers = {p.stem for p in config.embeddings_dir.glob("*.pkl")}
    new_wavs = [w for w in input_wavs if w.stem not in existing_speakers]
    
    if not new_wavs:
        return
    
    logger.info(f"Auto-registering {len(new_wavs)} new speaker(s) from input folder...")
    
    try:
        # Load embedding model if not already loaded
        if 'embedding' not in model_manager.models:
            device = model_manager.load_audio_models()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        inference = Inference(
            model_manager.models['embedding'],
            window="whole"
        ).to(device)
        
        for wav_path in new_wavs:
            speaker_name = wav_path.stem
            try:
                embedding = audio_processor._ensure_2d(inference(str(wav_path)))
                embedding_path = config.embeddings_dir / f"{speaker_name}.pkl"
                with open(embedding_path, 'wb') as f:
                    pickle.dump(embedding, f)
                logger.info(f"Auto-registered speaker: {speaker_name}")
            except Exception as e:
                logger.error(f"Failed to auto-register speaker {speaker_name}: {str(e)}")
    except Exception as e:
        logger.error(f"Error during auto-registration: {str(e)}")

def create_streamlit_ui():
    """Create Streamlit user interface"""
    
    # Initialize configuration and model manager
    base_dir = Path(__file__).parent
    config = AppConfig.create_default(base_dir)
    model_manager = ModelManager()
    audio_processor = AudioProcessor(config, model_manager)
    transcript_processor = TranscriptProcessor(model_manager)

    # Auto-register speakers from input folder on first run
    if 'speakers_auto_registered' not in st.session_state:
        with st.spinner("Auto-registering speakers from input folder..."):
            auto_register_speakers(config, model_manager, audio_processor)
        st.session_state.speakers_auto_registered = True

    def get_available_speakers():
        """Get list of speakers with saved embeddings"""
        return [p.stem for p in config.embeddings_dir.glob("*.pkl")]

    st.title("Enhanced Meeting Transcript Analysis System")
    
    tab1, tab2, tab3 = st.tabs(["Speaker Management", "Conversation Processing", "MP3 to WAV Converter"])

    # Tab 1: Speaker Management
    with tab1:
        st.header("Speaker Embedding Management")
        
        speaker_audio = st.file_uploader(
            "Upload Speaker Audio (WAV only)", 
            type=['wav']
        )
        
        speaker_name = st.text_input("Enter Speaker Name")
        
        if st.button("Save Speaker Embedding") and speaker_audio and speaker_name:
            try:
                audio_processor.validate_audio_file(speaker_audio)
                temp_path = config.temp_dir / f"temp_{speaker_audio.name}"
                
                with open(temp_path, "wb") as f:
                    f.write(speaker_audio.getvalue())
                
                embedding_model = model_manager.models.get('embedding')
                if not embedding_model:
                    device = model_manager.load_audio_models()
                
                inference = Inference(
                    model_manager.models['embedding'],
                    window="whole"
                )
                
                embedding = audio_processor._ensure_2d(inference(str(temp_path)))
                
                # Save embedding
                embedding_path = config.embeddings_dir / f"{speaker_name}.pkl"
                with open(embedding_path, 'wb') as f:
                    pickle.dump(embedding, f)
                
                st.success(f"Successfully saved embedding for {speaker_name}")
                
            except Exception as e:
                st.error(f"Failed to save speaker embedding: {str(e)}")
            finally:
                if 'temp_path' in locals() and temp_path.exists():
                    temp_path.unlink()
        
        st.subheader("Saved Speakers")
        saved_speakers = get_available_speakers()
        if saved_speakers:
            st.write(", ".join(saved_speakers))
        else:
            st.write("No saved speakers found")

    # Tab 2: Conversation Processing
    with tab2:
        st.header("Conversation Processing")
        
        # GPU Memory Management
        col1, col2 = st.columns([1, 5])
        with col1:
            if st.button("Clear GPU Memory"):
                model_manager.cleanup()
                st.success("GPU memory cleared successfully!")
        
        # Speaker Selection
        available_speakers = get_available_speakers()
        selected_speakers = st.multiselect(
            "Select Speakers in Conversation",
            options=available_speakers
        )
        
        # Audio Upload
        conversation_audio = st.file_uploader(
            "Upload Conversation Audio (WAV only)", 
            type=['wav']
        )

        if conversation_audio:
            try:
                audio_processor.validate_audio_file(conversation_audio)
                audio_path = config.input_dir / conversation_audio.name
                
                with open(audio_path, "wb") as f:
                    f.write(conversation_audio.getvalue())
                
                st.success(f"Conversation audio uploaded successfully: {conversation_audio.name}")

                if st.button("Start Processing"):
                    try:
                        # Process audio
                        with st.spinner("Processing audio and generating transcripts..."):
                            transcripts = audio_processor.process_conversation(
                                audio_path,
                                selected_speakers if selected_speakers else None
                            )
                            
                            if not transcripts:
                                st.error("No transcripts were generated from the audio")
                                return

                        # Process transcripts
                        with st.spinner("Enhancing transcripts with AI analysis..."):
                            processed_data = transcript_processor.process_transcripts(transcripts)
                            
                            # Display transcript comparison
                            transcript_processor.display_transcript_comparison(processed_data)
                            
                            # Display enhanced transcripts
                            st.subheader("Detailed Analysis by Segment")
                            for transcript in processed_data['segments']:
                                analysis = transcript.get('semantic_analysis', {})
                                topic = analysis.get('topic', 'No topic available')
                                
                                with st.expander(
                                    f"{transcript.get('speaker', 'Unknown')} "
                                    f"({transcript.get('similarity_score', 0)}% confidence) - {topic}"
                                ):
                                    # Display timing and text
                                    st.markdown(f"**Time:** {transcript.get('start_time', '0')}s - {transcript.get('end_time', '0')}s")
                                    st.markdown("**Original Text:**")
                                    st.info(transcript.get('text', 'No text available'))
                                    
                                    # Display analysis
                                    if analysis:
                                        st.markdown("**Semantic Analysis:**")
                                        
                                        sentiment = analysis.get('sentiment', 'neutral').lower()
                                        sentiment_colors = {
                                            "positive": "🟢 Positive",
                                            "negative": "🔴 Negative",
                                            "neutral": "⚪ Neutral"
                                        }
                                        st.markdown(f"**Sentiment:** {sentiment_colors.get(sentiment, sentiment)}")
                                        
                                        for section in ['key_points', 'action_items', 'technical_terms']:
                                            items = analysis.get(section, [])
                                            if items:
                                                st.markdown(f"**{section.replace('_', ' ').title()}:**")
                                                if isinstance(items, list):
                                                    for item in items:
                                                        st.markdown(f"- {item}")
                                                else:
                                                    st.markdown(items)

                            # Generate summary
                            try:
                                st.subheader("Meeting Summary")
                                with st.spinner("Generating summary..."):
                                    summary = transcript_processor.generate_summary(processed_data['segments'])
                                    st.markdown(summary)
                                    
                                    st.download_button(
                                        label="Download Summary",
                                        data=summary,
                                        file_name="meeting_summary.txt",
                                        mime="text/plain"
                                    )
                                    
                            except Exception as e:
                                st.error(f"Error generating summary: {str(e)}")
                                st.info("Transcripts were processed but summarization failed")
                                
                    except Exception as e:
                        st.error(f"Error processing audio: {str(e)}")
                        logger.error(f"Processing error: {str(e)}", exc_info=True)
                        
            except Exception as e:
                st.error(f"Error saving audio: {str(e)}")
            finally:
                if 'audio_path' in locals() and audio_path.exists():
                    audio_path.unlink()

    # Tab 3: MP3 to WAV Converter
    with tab3:
        st.header("MP3 to WAV Converter")
        
        mp3_file = st.file_uploader("Upload MP3 File", type=['mp3'])
        
        if mp3_file and st.button("Convert to WAV"):
            try:
                with st.spinner("Converting..."):
                    # Save MP3 temporarily
                    mp3_path = config.temp_dir / mp3_file.name
                    with open(mp3_path, "wb") as f:
                        f.write(mp3_file.getvalue())
                    
                    # Convert to WAV
                    wav_path = config.temp_dir / f"{mp3_path.stem}.wav"
                    subprocess.call(['ffmpeg', '-i', str(mp3_path), str(wav_path)])
                    
                    # Read WAV file
                    with open(wav_path, 'rb') as f:
                        wav_data = f.read()
                    
                    # Offer download
                    st.download_button(
                        label="Download WAV File",
                        data=wav_data,
                        file_name=wav_path.name,
                        mime="audio/wav"
                    )
                    st.success("Conversion successful! Click the button above to download.")
                    
            except Exception as e:
                st.error(f"Error converting file: {str(e)}")
            finally:
                # Cleanup
                if 'mp3_path' in locals() and mp3_path.exists():
                    mp3_path.unlink()
                if 'wav_path' in locals() and wav_path.exists():
                    wav_path.unlink()

def main():
    """Main application entry point"""
    try:
        st.set_page_config(
            page_title="Meeting Transcript Analysis",
            page_icon="🎙️",
            layout="wide"
        )
        create_streamlit_ui()
    except Exception as e:
        st.error(f"Application error: {str(e)}")
        logger.error(f"Application error: {str(e)}", exc_info=True)

if __name__ == "__main__":
    main()