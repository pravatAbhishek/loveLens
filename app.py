from flask import Flask , render_template , request
from utils.predictor import predict_outcome

app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict" , methods = ["POST"])
def predict():
    features = [
        int(request.form["talk"]),
        int(request.form["reply"]),
        int(request.form["meet"]),
        int(request.form["initiate"]),
        int(request.form["interest"]),
        int(request.form["confidence"]),
    ]

    result , probabilities  = predict_outcome(features)

    return render_template("result.html" , result = result , probabilities = probabilities)



if __name__ == "__main__":
    app.run(host="0.0.0.0" , port=5000)

