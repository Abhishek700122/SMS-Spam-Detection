"""Small Flask interface for the trained spam classifier."""
from pathlib import Path
import joblib
from flask import Flask, request, render_template_string

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "spam_classifier.joblib"
app = Flask(__name__)

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SMS Spam Detector</title>
<style>
body{font-family:Arial,sans-serif;background:#f3f5f4;margin:0;padding:40px 16px;color:#24332d}
main{max-width:650px;margin:auto;background:white;padding:30px;border-radius:12px;box-shadow:0 3px 16px #0001}
h1{margin-top:0;color:#31584a}textarea{width:100%;min-height:130px;padding:12px;box-sizing:border-box;border:1px solid #bbb;border-radius:7px;font:inherit}
button{margin-top:14px;background:#31584a;color:white;border:0;padding:12px 20px;border-radius:7px;cursor:pointer}
.result{margin-top:20px;padding:14px;background:#eef4f0;border-radius:8px}
small{color:#59645f}
</style>
</head>
<body><main>
<h1>SMS Spam Detection</h1>
<p>Enter a message to classify it as spam or legitimate.</p>
<form method="post">
<textarea name="message" placeholder="Type or paste a message here...">{{ message }}</textarea>
<button type="submit">Check message</button>
</form>
{% if result %}<div class="result"><strong>Prediction: {{ result }}</strong><br><small>This is a machine-learning estimate, not a guarantee that a message is safe.</small></div>{% endif %}
</main></body></html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    message, result = "", ""
    if request.method == "POST":
        message = request.form.get("message", "").strip()
        if not message:
            result = "Please enter a message."
        elif not MODEL_PATH.exists():
            result = "Model not found. Run train_model.py first."
        else:
            model = joblib.load(MODEL_PATH)
            result = "Spam" if model.predict([message])[0] == "spam" else "Legitimate"
    return render_template_string(PAGE, message=message, result=result)

if __name__ == "__main__":
    app.run(debug=True)
