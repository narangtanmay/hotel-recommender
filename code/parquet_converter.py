import pandas as pd
import sys
import os

def load_hotels_from_parquet(parquet_file_path: str, id_column: str = 'hotel_id') -> dict:
    """
    Reads a Parquet file and converts it into the exact nested Python dictionary
    expected by the find_matching_hotels pipeline.
    """
    if not os.path.isfile(parquet_file_path):
        print(f"Error: Parquet file not found at '{parquet_file_path}'. Make sure it's a file, not a directory.", file=sys.stderr)
        return {}

    try:
        df = pd.read_parquet(parquet_file_path)

        if id_column not in df.columns:
            if 'name' in df.columns:
                id_column = 'name'
            else:
                df['hotel_id'] = [f"hotel_{i}" for i in range(len(df))]
                id_column = 'hotel_id'

        nested_dict = {}
        records = df.to_dict(orient='records')

        for record in records:
            hotel_key = str(record.get(id_column))
            cleaned_record = {}

            for key, value in record.items():
                if str(key).lower().startswith('amenity_') or str(key).lower().startswith('has_'):
                    cleaned_record[key] = '1' if value in [True, 1, '1', 'True', 'true'] else '0'

                else:
                    if pd.isna(value):
                        cleaned_record[key] = "" if isinstance(value, str) else 0
                    else:
                        cleaned_record[key] = value

            if 'hotel_name' not in cleaned_record and 'name' in cleaned_record:
                cleaned_record['hotel_name'] = cleaned_record['name']

            nested_dict[hotel_key] = cleaned_record

        # print(f"Successfully loaded and formatted {len(nested_dict)} hotels.", file=sys.stderr)
        return nested_dict

    except Exception as e:
        print(f"FATAL ERROR reading Parquet: {e}", file=sys.stderr)
        return {}