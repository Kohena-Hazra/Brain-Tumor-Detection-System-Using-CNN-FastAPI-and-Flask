from fastapi import FastAPI, UploadFile, File
import tensorflow as tf
import numpy as np
from PIL import Image
import io

app = FastAPI()
model = tf.keras.models.load_model(
    r"C:\Users\KOHENA HAZRA\OneDrive\Desktop\Braintumorclassification\brain_tumor_cnn_model (1).h5"
)

classes = ['glioma','meningioma','notumor','pituitary']


def preprocess_image(image):

    image = image.convert("L")  # grayscale

    image = image.resize((128,128))

    image = np.array(image)/255.0

    image = np.expand_dims(image, axis=-1)  # (128,128,1)

    image = np.expand_dims(image, axis=0)   # (1,128,128,1)

    return image


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    contents = await file.read()

    # FIX HERE 👇
    image = Image.open(io.BytesIO(contents)).convert("L")

    img = preprocess_image(image)

    prediction = model.predict(img)

    index = np.argmax(prediction)

    label = classes[index]

    if label == "notumor":
        result = "No Tumor"

    elif label == "glioma":
        result = "Malignant"

    else:
        result = "Benign"

    return {
        "predicted_class": label,
        "result": result,
        "confidence": float(np.max(prediction))
    }