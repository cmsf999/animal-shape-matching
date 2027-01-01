# Notebooks

| Notebook | Purpose |
|---|---|
| `HTCV_Topic1_Colab_Notebook_v4.ipynb` | Full synthetic pipeline (Mustafa's notebook v3, loading its code from this repository) |
| `HTCV_Mesh_Validation.ipynb` | Quality check of the deformed mouse meshes and ground truth |

## Running them in Google Colab
1. Put the professor's `mouseModelSeminar-main` folder in your Google Drive under `MyDrive/htcv/`. It is private course material: do not add it to this repository.
2. Open the notebook in Colab and choose *Runtime > Run all*. Allow access to Google Drive when asked.

## About `src/htcv_lib.py`
This is a re-implementation written with Claude from the way notebook v3 calls the library. It is not Mustafa's original file, so matching errors differ from those saved in v3. "Hybrid" is a simple approximation, not the published Hybrid Functional Maps method.
