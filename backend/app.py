from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
# Enable CORS for all routes so React can talk to this API
CORS(app) 

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({"status": "active", "message": "Virtual Pharmacist Backend is running!"})

if __name__ == '__main__':
    # Run on port 5000
    app.run(debug=True, host='0.0.0.0', port=5000)