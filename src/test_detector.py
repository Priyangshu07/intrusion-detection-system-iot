from hybrid_detector import HybridDetector

detector = HybridDetector()

result = detector.predict(
    duration=10,
    bytes_=50000,
    pkts=200
)

print(result)