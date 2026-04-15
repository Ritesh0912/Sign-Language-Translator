import cv2
import sys

def test_webcam():
    print("Testing webcam access...")
    
    # Try to open camera
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ ERROR: Cannot open webcam!")
        print("Possible solutions:")
        print("1. Make sure no other app is using the webcam")
        print("2. Check if webcam is connected")
        print("3. Try different camera index (1, 2, etc.)")
        return False
    
    print("✅ Webcam opened successfully!")
    
    # Try to read a frame
    ret, frame = cap.read()
    if not ret:
        print("❌ ERROR: Cannot read from webcam!")
        cap.release()
        return False
    
    print("✅ Successfully read frame from webcam!")
    print(f"Frame shape: {frame.shape}")
    
    # Test different camera indices
    print("\nTesting different camera indices:")
    for i in range(5):
        test_cap = cv2.VideoCapture(i)
        if test_cap.isOpened():
            print(f"✅ Camera {i}: Available")
            test_cap.release()
        else:
            print(f"❌ Camera {i}: Not available")
    
    cap.release()
    return True

if __name__ == "__main__":
    test_webcam()

