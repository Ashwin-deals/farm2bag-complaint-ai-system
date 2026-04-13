import os
import json
import uuid
import re
import threading
from datetime import datetime

# Native .env parser to completely avoid 'pip/python3' OS pathing conflicts
def load_local_env():
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')
    if os.path.exists(env_path):
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#') and '=' in line:
                    k, v = line.split('=', 1)
                    os.environ[k.strip()] = v.strip().strip("'\"")
load_local_env()

from flask import Flask, render_template, request, jsonify
from src.ai_module import process_complaint
from src.mailer import send_acknowledgement_email_sync

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_FILE = os.path.join(BASE_DIR, "data", "results.json")

# Central lock for safe concurrent IO on results.json
file_lock = threading.Lock()

def load_results():
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return []
    return []

def save_results(results):
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=4)

def is_valid_email(email):
    # Simple regex validation for fundamental structure assurance
    return bool(re.match(r"^[^@]+@[^@]+\.[^@]+$", email))

def async_email_worker(customer_email, ticket_id, category, assigned_team):
    """
    Subroutine fired securely isolated in a thread. Manages physical mailing and synchronously
    updates the core database with final SENT/FAILED status securely bypassing read/write collisions.
    """
    success = send_acknowledgement_email_sync(customer_email, ticket_id, category, assigned_team)
    final_status = "SENT" if success else "FAILED"
    
    # Securely append outcome state directly to internal metrics
    with file_lock:
        results = load_results()
        for idx, res in enumerate(results):
            if res.get("ticket_id") == ticket_id:
                results[idx]["email_status"] = final_status
                break
        save_results(results)

@app.route("/")
def index():
    with file_lock:
        results = load_results()
    return render_template("index.html", results=results)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    complaint_text = data.get("complaint", "").strip()
    customer_id = data.get("customer_id", "").strip() or "—"
    customer_email = data.get("customer_email", "").strip()

    if not complaint_text:
        return jsonify({"error": "Complaint text is required"}), 400

    if not customer_email or not is_valid_email(customer_email):
        return jsonify({"error": "A valid customer email is required"}), 400

    # Ensure bulletproof, collision-resistant Ticket ID logic 
    ticket_id = f"TCK-{uuid.uuid4().hex[:8].upper()}"

    result = process_complaint(complaint_text)
    
    result["ticket_id"] = ticket_id
    result["complaint"] = complaint_text
    result["customer_id"] = customer_id
    result["customer_email"] = customer_email
    result["email_status"] = "QUEUED"
    result["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with file_lock:
        all_results = load_results()
        all_results.append(result)
        save_results(all_results)

    # Dispatch asynchronous execution strictly isolated so the UI isn't hung up!
    thread = threading.Thread(
        target=async_email_worker, 
        args=(customer_email, ticket_id, result["category"], result["assigned_to"])
    )
    thread.daemon = True
    thread.start()

    return jsonify(result)

@app.route("/history")
def history():
    """Return the most recent complaints as JSON for AJAX updates."""
    with file_lock:
        results = load_results()
    recent = results[-5:][::-1]  # last 5, newest first
    return jsonify(recent)

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)