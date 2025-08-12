from flask import Flask, request, jsonify
from keras.models import load_model
import numpy as np

app = Flask(__name__)

# Load the model
model = load_model('model.h5')

@app.route('/predict', methods=['POST'])
def predict():
    # Assuming the input is a JSON with an image (or a sequence of frames)
    data = request.get_json(force=True)
    frames = np.array(data['frames'])  # Assuming frames are sent as a list of arrays

    # Preprocess frames if necessary and reshape to match model input shape
    frames = frames.reshape(1, 30, 100)  # Adjust the shape according to your model

    # Get predictions
    predictions = model.predict(frames)
    predicted_class = np.argmax(predictions, axis=1)

    return jsonify({'prediction': predicted_class.tolist()})

if __name__ == '__main__':
    app.run(debug=True)
