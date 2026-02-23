from flask import Flask, request, jsonify
from flask_cors import CORS
import sys

from app import find_matching_hotels
from parquet_converter import load_hotels_from_parquet

app = Flask(__name__)
CORS(app) 

print("Loading parquet data...")
PARQUET_FILE = r'data/hotels/resultlist_Kopenhagen.parquet' 
HOTELS_DATA = load_hotels_from_parquet(PARQUET_FILE, id_column='hotel_name')

@app.route('/api/search', methods=['POST'])
def search_api():
    req_data = request.get_json()
    user_query = req_data.get("query", "")

    if not user_query:
        return jsonify({"results": [], "status": "empty query"})
    
    # Run your hybrid search pipeline!
    results = find_matching_hotels(user_query, HOTELS_DATA)

    if results is None:
        return jsonify({"results": [], "message": "Invalid query."})
    
    return jsonify({
        "results": results, 
        "message": f"Found {len(results)} matches!"
    })

if __name__ == '__main__':
    # Run the server on port 5000
    app.run(debug=True, port=5000)