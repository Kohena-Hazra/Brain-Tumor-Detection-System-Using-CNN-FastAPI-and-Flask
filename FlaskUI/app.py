from flask import Flask, render_template, request
import requests

app = Flask(__name__)

API_URL = "http://127.0.0.1:8000/predict"

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    files = {"file": (file.filename, file.stream, file.mimetype)}

    response = requests.post(API_URL, files=files)

    print("Status Code:", response.status_code)
    print("Raw Response:", response.text)   # DEBUG LINE

    if response.status_code != 200:
        return "API Error: " + response.text

    try:
        result = response.json()
    except Exception as e:
        return "JSON Error: " + str(e) + "<br>" + response.text

    return render_template("result.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)