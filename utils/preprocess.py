
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

IMG_SIZE = 224

def preprocess_image(img_path):
    # EfficientNet-B0 expects 224x224
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    # Using the official EfficientNet preprocessing
    img_array = preprocess_input(img_array)
    return img_array
