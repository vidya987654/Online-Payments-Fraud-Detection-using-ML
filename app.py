import os
import pickle

import numpy as np
from flask import Flask, redirect, render_template, request, url_for


MODEL_PATH = os.path.join(os.path.dirname(__file__), "payments.pkl")

with open(MODEL_PATH, "rb") as model_file:
    model_data = pickle.load(model_file)

model = model_data["model"]
type_encoder = model_data["type_encoder"]
label_encoder = model_data["label_encoder"]

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/home")
def home_alias():
    return render_template("home.html")


@app.route("/predict")
def predict_page():
    return render_template("predict.html")


@app.route("/pred", methods=["POST"])
def predict():
    step = float(request.form["step"])
    txn_type = request.form["type"]
    amount = float(request.form["amount"])
    oldbalance_org = float(request.form["oldbalanceOrg"])
    newbalance_orig = float(request.form["newbalanceOrig"])
    oldbalance_dest = float(request.form["oldbalanceDest"])
    newbalance_dest = float(request.form["newbalanceDest"])

    try:
        encoded_type = type_encoder.transform([txn_type])[0]
    except ValueError:
        encoded_type = 0

    amount_log = np.log1p(amount)
    features = np.array([[
        step,
        encoded_type,
        amount_log,
        oldbalance_org,
        newbalance_orig,
        oldbalance_dest,
        newbalance_dest,
    ]])

    pred_encoded = model.predict(features)
    pred_label = label_encoder.inverse_transform(pred_encoded)
    is_fraud = int(pred_label[0]) == 1
    prediction_text = "Fraud" if is_fraud else "Not Fraud"

    return render_template(
        "submit.html",
        prediction_text=prediction_text,
        is_fraud=is_fraud,
        result_class="fraud" if is_fraud else "safe",
    )


@app.route("/pred", methods=["GET"])
def prediction_redirect():
    return redirect(url_for("predict_page"))


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)

