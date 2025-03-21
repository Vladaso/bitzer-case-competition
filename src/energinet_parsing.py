import requests
import json
import urllib.parse

# Base URL for datasets and metadata endpoints.
DATASET_BASE_URL = "https://api.energidataservice.dk/dataset"
META_BASE_URL = "https://api.energidataservice.dk/meta/dataset"

def build_url(endpoint_base, identifier, params):
    """
    Constructs the URL for a given endpoint and query parameters.

    Parameters:
        endpoint_base (str): Base URL (e.g., for dataset or metadata).
        identifier (str): Name of the dataset or metadata type.
        params (dict): Dictionary of query parameters.

    Returns:
        str: The fully constructed URL.
    """
    # Start with the endpoint URL and dataset identifier.
    url = f"{endpoint_base}/{identifier}?"
    
    # Prepare the parameters dictionary.
    # For the 'filter' key, if the value is a dictionary, convert it to a JSON string.
    processed_params = {}
    for key, value in params.items():
        if key == "filter" and isinstance(value, dict):
            # Convert the dictionary to a JSON string.
            # Do not pretty-print; ensure it's compact.
            json_str = json.dumps(value, separators=(',', ':'))
            # URL encode the JSON string.
            processed_params[key] = urllib.parse.quote(json_str)
        else:
            processed_params[key] = str(value)
    
    # Concatenate all parameters into a query string.
    query_string = "&".join([f"{key}={val}" for key, val in processed_params.items() if val])
    return url + query_string

def get_dataset(dataset_name, start=None, end=None, columns=None,
                filter=None, sort=None, offset=None, limit=None):
    params = {}
    if start:
        params["start"] = start
    if end:
        params["end"] = end
    if columns:
        params["columns"] = ",".join(columns) if isinstance(columns, list) else columns
    if filter:
        params["filter"] = filter  # Use the parameter as provided.
    if sort:
        params["sort"] = sort
    if offset is not None:
        params["offset"] = offset
    if limit is not None:
        params["limit"] = limit
    url = build_url(DATASET_BASE_URL, dataset_name, params)
    response = requests.get(url)
    response.raise_for_status()
    return response.json()


def get_metadata(identifier, meta_type="dataset"):
    """
    Retrieves metadata for a dataset, group, or organization from the API.

    Parameters:
        identifier (str): The dataset, group, or organization identifier.
        meta_type (str): Type of metadata ("dataset", "group", or "organization").

    Returns:
        dict: Parsed JSON metadata.
    """
    url = f"{META_BASE_URL}/{identifier}?"
    response = requests.get(url)
    response.raise_for_status()
    return response.json()

if __name__ == "__main__":
    dataset = "DeclarationProduction"
    params = {
        "start": "2022-05-01",
        "end": "2022-06-01",
        "filter": {"PriceArea": ["DK1"]},  # Fixed parameter name here
        "limit": 4
    }

    try:
        data = get_dataset(dataset, **params)
        print("Data retrieved successfully:")
        print(json.dumps(data, indent=2))
    except requests.exceptions.HTTPError as e:
        print(f"An HTTP error occurred: {e}")
    except Exception as ex:
        print(f"An error occurred: {ex}")
