from pathlib import Path

import requests

DEFAULT_PATH = Path(__file__).resolve().parent / "data" / "raw" / "France_Toulouse_2024.pb"


def download_dataset(url="https://pabulib.org/download/France_Toulouse_2024.pb", save_path=DEFAULT_PATH):
    """
    Downloads a dataset from the specified URL and saves it to the given path.

    Args:
        url (str): The URL of the dataset to download.
        save_path (str): The local file path where the dataset will be saved.
    Returns:
        str: The path to the saved dataset file.
    """
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()  # Raise an error for bad responses

        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'wb') as file:
            for chunk in response.iter_content(chunk_size=8192):
                file.write(chunk)

        print(f"Dataset downloaded successfully and saved to {save_path}")
        return str(save_path)

    except requests.exceptions.RequestException as e:
        print(f"An error occurred while downloading the dataset: {e}")
        return None
