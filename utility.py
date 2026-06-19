import tensorflow as tf
import numpy as np
import json

def process_image(image):
    
    image_tensor = tf.convert_to_tensor(image, dtype=tf.float32)
    image_resized = tf.image.resize(image_tensor, (224, 224))
    image_normalized = image_resized / 255.0
    return image_normalized.numpy()

def load_class_names(json_path):
    
    with open(json_path, 'r') as f:
        class_names = json.load(f)
    return class_names