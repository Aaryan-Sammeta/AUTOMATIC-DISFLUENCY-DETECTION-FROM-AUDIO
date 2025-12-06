import os
import torch
import torchaudio
import pandas as pd
import numpy as np
import whisper_timestamped as whisper
from transformers import BertTokenizerFast, BertForTokenClassification, Wav2Vec2FeatureExtractor
from models import AcousticModel, MultimodalModel
import warnings

warnings.filterwarnings("ignore")

# Get the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class DisfluencyDetector:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.labels = ['FP', 'RP', 'RV', 'RS', 'PW']
        self.load_models()

    def load_models(self):
        print(f"Loading models on {self.device}...")
        
        # 1. Load Whisper ASR
        model_path_asr = os.path.join(BASE_DIR, 'demo_models', 'asr')
        self.asr_model = whisper.load_model(model_path_asr, device='cpu')
        self.asr_model.to(self.device)
        
        # 2. Load Language Model (BERT)
        self.tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
        self.language_model = BertForTokenClassification.from_pretrained('bert-base-uncased', num_labels=5)
        # strict=False to handle version mismatch
        model_path_lang = os.path.join(BASE_DIR, 'demo_models', 'language.pt')
        self.language_model.load_state_dict(torch.load(model_path_lang, map_location='cpu'), strict=False)
        self.language_model.config.output_hidden_states = True
        self.language_model.to(self.device)
        self.language_model.eval()

        # 3. Load Acoustic Model (WavLM)
        self.feature_extractor = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0, do_normalize=True, return_attention_mask=False)
        self.acoustic_model = AcousticModel()
        model_path_acoustic = os.path.join(BASE_DIR, 'demo_models', 'acoustic.pt')
        self.acoustic_model.load_state_dict(torch.load(model_path_acoustic, map_location='cpu'))
        self.acoustic_model.to(self.device)
        self.acoustic_model.eval()

        # 4. Load Multimodal Model
        self.multimodal_model = MultimodalModel()
        model_path_multi = os.path.join(BASE_DIR, 'demo_models', 'multimodal.pt')
        self.multimodal_model.load_state_dict(torch.load(model_path_multi, map_location='cpu'))
        self.multimodal_model.to(self.device)
        self.multimodal_model.eval()
        
        print("All models loaded successfully.")

    def process_audio(self, audio_file):
        # Load and resample audio
        audio, orgnl_sr = torchaudio.load(audio_file)
        audio_rs = torchaudio.functional.resample(audio, orgnl_sr, 16000)[0, :]
        # Keep on CPU for preprocessing steps (Whisper & Feature Extractor expect CPU/Numpy often)
        return audio_rs

    def run_asr(self, audio_rs):
        # Ensure audio is on the same device as model if needed, or CPU if whisper handles it.
        # In demo.py, audio_rs was effectively on CPU.
        # Whisper transcribe handles moving to device internally usually.
        result = whisper.transcribe(self.asr_model, audio_rs, language='en', beam_size=5, temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0))
        words = []
        for segment in result['segments']:
            words += segment['words']
        text_df = pd.DataFrame(words)
        if not text_df.empty:
            text_df['text'] = text_df['text'].str.lower()
            text_df = text_df.dropna(subset=['start', 'end']).reset_index(drop=True)
        return text_df

    def run_language_based(self, audio_file, text_df):
        if text_df.empty:
            # Handle empty transcript case
            return None, None

        text = ' '.join(text_df['text'])
        tokens = self.tokenizer(text, return_tensors="pt")
        input_ids = tokens['input_ids'].to(self.device)

        with torch.no_grad():
            output = self.language_model(input_ids=input_ids)
            probs = torch.sigmoid(output.logits)
            preds = (probs > 0.5).int()[0][1:-1]
            emb = output.hidden_states[-1][0][1:-1]

        # Convert to dataframe
        pred_columns = [f"pred{i}" for i in range(preds.shape[1])]
        pred_df = pd.DataFrame(preds.cpu(), columns=pred_columns)
        emb_columns = [f"emb{i}" for i in range(emb.shape[1])]
        emb_df = pd.DataFrame(emb.detach().cpu(), columns=emb_columns)
        df = pd.concat([text_df, pred_df, emb_df], axis=1)

        return self.convert_word_to_framelevel(audio_file, df)

    def run_acoustic_based(self, audio_rs):
        # Prepare features
        # audio_rs is now CPU tensor from process_audio
        # Ensure audio_rs is a numpy array for feature extractor
        if isinstance(audio_rs, torch.Tensor):
            audio_rs = audio_rs.numpy()
            
        audio_feats = self.feature_extractor(audio_rs, sampling_rate=16000).input_values[0]
        
        # Chunking to avoid OOM
        chunk_size = 100000  # Adjust this value based on available memory
        audio_feats_tensor = torch.Tensor(audio_feats).unsqueeze(0)
        
        if audio_feats_tensor.shape[1] > chunk_size:
            print(f"Audio too long ({audio_feats_tensor.shape[1]} samples), processing in chunks...")
            emb_list = []
            output_list = []
            
            for i in range(0, audio_feats_tensor.shape[1], chunk_size):
                chunk = audio_feats_tensor[:, i:i+chunk_size].to(self.device)
                with torch.no_grad():
                    emb_chunk, output_chunk = self.acoustic_model(chunk)
                    emb_list.append(emb_chunk.cpu())
                    output_list.append(output_chunk.cpu())
            
            emb = torch.cat(emb_list, dim=1)
            output = torch.cat(output_list, dim=1)
            
            # Move back to device for subsequent operations if needed, or keep on CPU
            # For consistency with original code, let's move back to device but be careful
            emb = emb.to(self.device)
            output = output.to(self.device)
            
        else:
            audio_feats_tensor = audio_feats_tensor.to(self.device)
            with torch.no_grad():
                emb, output = self.acoustic_model(audio_feats_tensor)

        probs = torch.sigmoid(output)
        preds = (probs > 0.5).int()[0]
        emb = emb[0]
        
        return emb, preds

    def run_multimodal(self, language_emb, acoustic_emb):
        if language_emb is None:
            # Fallback if language failed (e.g. no speech)
            return None

        # Align sizes
        min_size = min(language_emb.size(0), acoustic_emb.size(0))
        language = language_emb[:min_size].unsqueeze(0).to(self.device)
        acoustic = acoustic_emb[:min_size].unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.multimodal_model(language, acoustic)
            probs = torch.sigmoid(output)
            preds = (probs > 0.5).int()[0]
        
        return preds

    def convert_word_to_framelevel(self, audio_file, df):
        df['end'] = df['end'] + 0.01
        info = torchaudio.info(audio_file)
        end = info.num_frames / info.sample_rate

        frame_time = np.arange(0, end, 0.01).tolist()
        num_labels = len(self.labels)
        frame_pred = [[0] * num_labels] * len(frame_time)
        frame_emb = [[0] * 768] * len(frame_time)

        for idx, row in df.iterrows():
            if pd.isna(row['start']) or pd.isna(row['end']):
                continue
            start_idx = round(row['start'] * 100)
            end_idx = round(row['end'] * 100)
            end_idx = min(end_idx, len(frame_time))
            if end_idx > start_idx:
                frame_pred[start_idx:end_idx] = [[row['pred' + str(pidx)] for pidx in range(num_labels)]] * (end_idx - start_idx)
                frame_emb[start_idx:end_idx] = [[row['emb' + str(eidx)] for eidx in range(768)]] * (end_idx - start_idx)

        frame_emb = torch.Tensor(np.array(frame_emb)[::2])
        frame_pred = torch.Tensor(np.array(frame_pred)[::2])

        return frame_emb, frame_pred

    def predict(self, audio_file_path):
        # 1. Preprocess Audio
        audio_rs = self.process_audio(audio_file_path)

        # 2. Run ASR
        text_df = self.run_asr(audio_rs)
        
        # 3. Run Language Model
        language_emb, lang_preds = self.run_language_based(audio_file_path, text_df)

        # 4. Run Acoustic Model
        acoustic_emb, acoustic_preds = self.run_acoustic_based(audio_rs)

        # 5. Run Multimodal Model
        final_preds = self.run_multimodal(language_emb, acoustic_emb)

        if final_preds is None:
             # Fallback to acoustic if language failed or return empty
             final_preds = acoustic_preds

        # Format output
        results = []
        for i, row in enumerate(final_preds.cpu().numpy()):
            frame_time = round(i * 0.02, 2)
            # Only include frames where a disfluency is detected to keep payload small? 
            # Or return all? User asked for CSV output style, so let's return all or list of dicts.
            # Let's return a list of dicts.
            result_row = {
                "time": frame_time,
                "FP": int(row[0]),
                "RP": int(row[1]),
                "RV": int(row[2]),
                "RS": int(row[3]),
                "PW": int(row[4])
            }
            results.append(result_row)
            
        return results
