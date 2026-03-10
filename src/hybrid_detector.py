import joblib
import torch
import numpy as np
import pandas as pd
from pathlib import Path


class HybridNN(torch.nn.Module):
    
    def __init__(self, input_size):
        super().__init__()
        
        self.network = torch.nn.Sequential(
            torch.nn.Linear(input_size, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 1)
        )
        
    def forward(self, x):
        return self.network(x)


class HybridDetector:

    def __init__(self):

        BASE_DIR = Path(__file__).resolve().parents[1]

        model_path = BASE_DIR / "models" / "ml" / "random_forest.pkl"
        feature_path = BASE_DIR / "models" / "ml" / "feature_list.pkl"
        dl_path = BASE_DIR / "models" / "dl" / "hybrid_model.pth"

        self.rf_model = joblib.load(model_path)
        self.feature_list = joblib.load(feature_path)

        self.dl_model = HybridNN(len(self.feature_list))
        self.dl_model.load_state_dict(
            torch.load(dl_path, map_location="cpu")
        )
        self.dl_model.eval()
    
    
    def predict(self, duration, bytes_, pkts):
        
        # Engineer features
        
        packet_rate = pkts / (duration + 1e-6)
        
        byte_rate = bytes_ / (duration + 1e-6)
        
        avg_packet_size = bytes_ / (pkts + 1)
        
        
        # Correct feature order
        
        features = [
            duration,
            bytes_,
            pkts,
            packet_rate,
            byte_rate,
            avg_packet_size
        ]
        
        
        # Convert to DataFrame (required for sklearn)
        
        X = pd.DataFrame(
            [features],
            columns=self.feature_list
        )
        
        
        # Random Forest prediction
        
        rf_prob = self.rf_model.predict_proba(X)[0][1]
        
        
        # Deep Learning prediction
        
        with torch.no_grad():
            
            dl_prob = torch.sigmoid(
                self.dl_model(torch.FloatTensor(X.values))
            ).numpy()[0][0]
        
        
        # Hybrid prediction
        THRESHOLD=0.7
        
        hybrid_prob = (rf_prob + dl_prob) / 2
        
        prediction = "ATTACK" if hybrid_prob > THRESHOLD else "NORMAL"
        
        
        return {
            "prediction": prediction,
            "attack_probability": float(hybrid_prob),
            "rf_probability": float(rf_prob),
            "dl_probability": float(dl_prob)
        }