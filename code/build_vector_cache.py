import pickle
import sys
from sentence_transformers import SentenceTransformer
from parquet_converter import load_hotels_from_parquet
from app import create_hotel_text_representation

CACHE_FILE = "hotel_embeddings_cache.pkl"
TEXT_DUMP_FILE = "semantic_strings_dump.txt"
PARQUET_FILE = r'data/hotels/resultlist_Kopenhagen.parquet'

def build_cache_and_dump():
    print("Loading parquet...")
    hotels_data = load_hotels_from_parquet(PARQUET_FILE, id_column='hotel_name')

    if not hotels_data:
        print("failed to load")
        sys.exit(1)

    print("loading model...")
    embedder = SentenceTransformer('all-MiniLM-L6-v2')

    cache_data = {}
    hotel_ids = list(hotels_data.keys())

    print(f"generating text and vectors for {len(hotel_ids)} hotels...")
    hotel_texts = [create_hotel_text_representation(hotels_data[hid]) for hid in hotel_ids]
    embeddings = embedder.encode(hotel_texts)

    print("saving text dump...")
    with open(TEXT_DUMP_FILE, "w", encoding="utf-8") as txt_file:
        for i, hid in enumerate(hotel_ids):
            txt_file.write(f"=== {hid} ===\n{hotel_texts[i]}\n\n")
            
            cache_data[hid] = {
                "vector": embeddings[i]
            }

    print("saving pickle...")
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(cache_data, f)

    print("done.")

if __name__ == "__main__":
    build_cache_and_dump()