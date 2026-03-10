from scapy.all import sniff
import time
import csv
from hybrid_detector import HybridDetector


print("Loading Hybrid Intrusion Detection Engine...")
detector = HybridDetector()
print("HybridDetector initialized successfully")


LOG_FILE = "logs/realtime_detection_log.csv"

try:
    with open(LOG_FILE, "x") as f:
        f.write("timestamp,duration,bytes,pkts,prediction,attack_probability\n")
except FileExistsError:
    pass


WINDOW_SIZE = 20

start_time = time.time()
total_bytes = 0
total_pkts = 0


def process_packet(packet):
    
    global start_time, total_bytes, total_pkts
    
    total_pkts += 1
    total_bytes += len(packet)
    
    duration = time.time() - start_time
    
    if total_pkts >= WINDOW_SIZE:
        
        result = detector.predict(
            duration,
            total_bytes,
            total_pkts
        )
        
        print(
            f"[{time.strftime('%H:%M:%S')}] "
            f"{result['prediction']} "
            f"Prob={result['attack_probability']:.4f}"
        )
        
        with open(LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                time.strftime("%Y-%m-%d %H:%M:%S"),
                round(duration, 3),
                total_bytes,
                total_pkts,
                result["prediction"],
                round(result["attack_probability"], 4)
            ])
        
        # reset window
        start_time = time.time()
        total_bytes = 0
        total_pkts = 0


def start_detection():
    
    print("Starting Real-Time Intrusion Detection...")
    print("Waiting for traffic...\n")
    
    sniff(prn=process_packet, store=False)


if __name__ == "__main__":
    start_detection()