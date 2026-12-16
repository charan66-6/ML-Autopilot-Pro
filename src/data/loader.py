
from pathlib import Path
import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


def load_dataset(file):
    """
    Load CSV or Excel files into a pandas DataFrame.
    """

    filename = getattr(file, "name", "")
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "Unsupported file format. Upload CSV, XLSX, or XLS."
        )

    try:
        file.seek(0)

        if extension == ".csv":

            try:
                df = pd.read_csv(
                    file,
                    encoding="utf-8-sig"
                )

            except UnicodeDecodeError:
                file.seek(0)

                df = pd.read_csv(
                    file,
                    encoding="latin-1"
                )

        else:
            df = pd.read_excel(file)

    except pd.errors.EmptyDataError:
        raise ValueError("The uploaded CSV file is empty.")

    except Exception as error:
        raise ValueError(
            f"Unable to read the uploaded file: {error}"
        )

    # Clean column names
    df.columns = [
        col.strip() if isinstance(col, str) else col
        for col in df.columns
    ]

    return df
