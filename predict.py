import argparse
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from PIL import Image
from utility import process_image, load_class_names

parser = argparse.ArgumentParser(description="Predict flower species from an image using a saved Keras model.")

parser.add_argument('image_path', type=str, help="Path to the input flower image")
parser.add_argument('saved_model', type=str, help="Path to the saved Keras model folder/file")

parser.add_argument('--top_k', type=int, default=5, help="Return the top K most likely classes")
parser.add_argument('--category_names', type=str, default=None, help="Path to a JSON file mapping labels to flower names")

args = parser.parse_args()

print(f"\n[INFO] Loading trained model from: '{args.saved_model}'...")
model = tf.keras.models.load_model(args.saved_model, custom_objects={'KerasLayer': hub.KerasLayer})

def predict(image_path, model, top_k):
    pil_image = Image.open(image_path)
    image_np = np.asarray(pil_image)
    
    processed_image = process_image(image_np)
    input_batch = np.expand_dims(processed_image, axis=0)
    
    predictions = model.predict(input_batch)[0]
    
    top_k_indices = predictions.argsort()[-top_k:][::-1]
    top_k_probs = predictions[top_k_indices]

    top_k_classes = [str(idx + 1) for idx in top_k_indices]
    
    return top_k_probs, top_k_classes

print("[INFO] Performing inference...")
probs, classes = predict(args.image_path, model, args.top_k)

print("\n================== PREDICTION RESULTS ==================")
if args.category_names:
    try:
        class_names = load_class_names(args.category_names)
        flower_names = [class_names[cls] for cls in classes]
        for i in range(len(probs)):
            print(f"Rank {i+1}: Flower Name: {flower_names[i]:<25} | Probability: {probs[i]:.4f}")
    except Exception as e:
        print(f"[WARNING] Error mapping names: {e}. Showing Class IDs instead.")
        for i in range(len(probs)):
            print(f"Rank {i+1}: Class ID: {classes[i]:<10} | Probability: {probs[i]:.4f}")
else:
    for i in range(len(probs)):
        print(f"Rank {i+1}: Class ID: {classes[i]:<10} | Probability: {probs[i]:.4f}")
print("========================================================\n")