import tensorflow as tf
import numpy as np
from PIL import Image

model = tf.keras.models.load_model("model.h5")

with open("classes.txt") as f:
    classes = f.read().splitlines()

def predict_image(path):
    img = Image.open(path).resize((224,224))
    img = np.array(img) / 255.0
    img = img.reshape(1,224,224,3)

    pred = model.predict(img)
    return classes[np.argmax(pred)]

print(predict_image("test.jpg"))
