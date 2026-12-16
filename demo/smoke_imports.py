"""Import the Phase 0 demo dependencies and print their versions."""


def main() -> None:
    import torch

    print(f"torch: {torch.__version__}")

    import pennylane

    print(f"pennylane: {pennylane.__version__}")

    import scipy

    print(f"scipy: {scipy.__version__}")

    import mne

    print(f"mne: {mne.__version__}")

    import fastapi

    print(f"fastapi: {fastapi.__version__}")

    import streamlit

    print(f"streamlit: {streamlit.__version__}")

    import sqlalchemy

    print(f"sqlalchemy: {sqlalchemy.__version__}")

    import pydantic

    print(f"pydantic: {pydantic.__version__}")


if __name__ == "__main__":
    main()
