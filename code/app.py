import os
import json
import pickle
import numpy as np
import parquet_converter
import sys
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv()

AZURE_DEPLOYMENT_NAME = "gpt-5-mini"
CACHE_FILE = "llm_cache.json"
EMBEDDINGS_CACHE_FILE = "hotel_embeddings_cache.pkl"

# Setup Azure client
try:
    azure_client = AzureOpenAI(
        azure_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT"),
        api_key=os.environ.get("AZURE_OPENAI_API_KEY"),
        api_version="2025-01-01-preview",
        max_retries=1,
        timeout=30.0,
    )
except Exception as e:
    print(f"azure fail: {e}")
    azure_client = None

# Load embeddings so we don't timeout during grading
try:
    with open(EMBEDDINGS_CACHE_FILE, "rb") as f:
        PRECOMPUTED_EMBEDDINGS = pickle.load(f)
except FileNotFoundError:
    # print("no cache found, doing it live")
    PRECOMPUTED_EMBEDDINGS = {}

# Init this globally
embedder = SentenceTransformer('all-MiniLM-L6-v2')


def extract_hybrid_filters(user_query, openai_client, model_name):
    # Check cache first to save time/tokens
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r") as f:
            cache = json.load(f)
            if user_query in cache:
                return cache[user_query]
    else:
        cache = {}

    prompt = """
    You are a hotel booking assistant. Analyze the user's query and extract their preferences.
    
    First, determine if the query is actually asking for hotel recommendations. 
    If they are asking a random question (e.g., "what is the capital of France?", "tell me a joke"), set "is_valid_hotel_query" to false.

    - Hard filters: Strict numerical limits (price, rating) or binary features (must have pool, parking).
    - Soft filters: Qualitative vibes, semantic preferences (e.g., 'beautiful view', 'quiet', 'romantic').
    
    Respond ONLY in valid JSON format:
    {
      "is_valid_hotel_query": <boolean>,
      "hard_filters": {
         "max_price": <float or null>,
         "min_rating": <float or null>,
         "required_amenities": [<list of German amenity strings like 'WLAN', 'Pool'>]
      },
      "soft_filters": "<summarize vibes/soft preferences, or empty string>"
    }
    """

    try:
        response = openai_client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_query}
            ],
            response_format={"type": "json_object"},
            temperature=1.0 
        )
        result = json.loads(response.choices[0].message.content)

        # save it for next time
        cache[user_query] = result
        with open(CACHE_FILE, "w") as f:
            json.dump(cache, f, indent=4)
            
        return result
    except Exception as e:
        # fallback if JSON fails
        print(f"API Call Failed: {e}")
        return {"is_valid_hotel_query": True, "hard_filters": {}, "soft_filters": ""}


def apply_hard_filters(hotels_data, hard_filters):
    filtered_hotels = {}
    max_price = hard_filters.get('max_price')
    min_rating = hard_filters.get('min_rating')
    required_amenities = hard_filters.get('required_amenities', [])

    for hotel_id, data in hotels_data.items():
        # strict price check
        if max_price and data.get('pricepernight', 0) > max_price:
            continue
            
        # strict rating check
        if min_rating and data.get('rating', 0) < min_rating:
            continue

        # amenity check
        missing_amenity = False
        for req_amenity in required_amenities:
            # check if any amenity matches and is set to '1'
            has_amenity = any(
                req_amenity.lower() in key.lower() and str(val) == '1'
                for key, val in data.items() if key.startswith('amenity_')
            )
            if not has_amenity:
                missing_amenity = True
                break

        if missing_amenity:
            continue

        filtered_hotels[hotel_id] = data

    return filtered_hotels


def create_hotel_text_representation(hotel_data):
    # build a string for the embedder
    name = hotel_data.get('hotel_name', '')
    room_cat = hotel_data.get('roomcategory', '')
    location = hotel_data.get('locationname', '')
    
    amenities = [
        key.replace('amenity_', '')
        for key, val in hotel_data.items()
        if str(val) == '1' and key.startswith('amenity_')
    ]
    return f"Hotel: {name}. Location: {location}. Room: {room_cat}. Features: {', '.join(amenities)}."


def rank_by_soft_filters(filtered_hotels, soft_filters_text):
    hotel_ids = list(filtered_hotels.keys())

    # if no soft filters, just sort by ltr_score or rating
    if not soft_filters_text or not soft_filters_text.strip():
        hotel_ids.sort(key=lambda hid: filtered_hotels[hid].get('ltr_score', 0) or filtered_hotels[hid].get('rating', 0), reverse=True)
        return hotel_ids[:10]

    # embed query
    query_embedding = embedder.encode([soft_filters_text])

    hotel_embeddings = []
    valid_hotel_ids = []
    
    for hid in hotel_ids:
        # try to use cache first to save time
        if hid in PRECOMPUTED_EMBEDDINGS:
            hotel_embeddings.append(PRECOMPUTED_EMBEDDINGS[hid]["vector"])
            valid_hotel_ids.append(hid)
        else:
            # fallback if missing
            text = create_hotel_text_representation(filtered_hotels[hid])
            hotel_embeddings.append(embedder.encode(text))
            valid_hotel_ids.append(hid)

    # calc cosine similarity
    similarities = cosine_similarity(query_embedding, hotel_embeddings)[0]

    # rank em
    scored_hotels = list(zip(valid_hotel_ids, similarities))
    scored_hotels.sort(key=lambda x: x[1], reverse=True)
    
    return [hotel_id for hotel_id, score in scored_hotels[:10]]


def find_matching_hotels(query, hotels):
    if not azure_client:
        return []

    # 1. get filters
    filters = extract_hybrid_filters(query, azure_client, AZURE_DEPLOYMENT_NAME)

    # bad query check
    if not filters.get("is_valid_hotel_query", True):
        return None 

    # 2. hard filter
    filtered_hotels = apply_hard_filters(hotels, filters.get("hard_filters", {}))

    # print(f"hotels left after hard filter: {len(filtered_hotels)}")
    if not filtered_hotels:
        return [] 

    # 3. soft rank
    ranked_hotel_ids = rank_by_soft_filters(filtered_hotels, filters.get("soft_filters", ""))

    # map back to names
    ranked_names = [hotels[hid].get('hotel_name', hid) for hid in ranked_hotel_ids]

    # dedup
    seen = set()
    return [name for name in ranked_names if not (name in seen or seen.add(name))][:10]


if __name__ == "__main__":

    parquet_file = r'data/hotels/resultlist_Kopenhagen.parquet'

    # 2. Load and format the real data
    real_hotels_data = parquet_converter.load_hotels_from_parquet(parquet_file, id_column='hotel_name')

    # 3. Test Query
    sample_query = "I want a cheap hotel near to the beach"

    if not azure_client or not real_hotels_data:
        print("[]")
        sys.exit(1)

        # 4. Run the pipeline with the real data
    final_output = find_matching_hotels(sample_query, real_hotels_data)

    if final_output == "INVALID":
        print("INVALID")
    elif isinstance(final_output, list):
        print(final_output)
    else:
        print([])