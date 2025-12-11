# Laptop Category Recommender (Streamlit)

A small Sistem Pendukung Keputusan (SPK) project that classifies laptop needs (Gaming, Editing, Office, Pelajar)
based on laptop specifications. Implemented in Python and Streamlit.

## Files
- `train_model.py` : Script to train the model (uses sample_synthetic_laptops.csv if no dataset is provided)
- `app.py` : Streamlit app; run with `streamlit run app.py`
- `sample_synthetic_laptops.csv` : Small synthetic dataset to allow training without external data
- `requirements.txt` : Python dependencies

## How to use
1. (Optional) If you have the Kaggle Laptop Price dataset saved as `laptops.csv`, put it in the same folder.
   Otherwise the script uses the included sample dataset.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
3. Train the model:
   ```
   python train_model.py --input laptops.csv
   ```
   or if you don't have `laptops.csv`:
   ```
   python train_model.py
   ```
   This will create `model.pkl`.
4. Run the Streamlit app:
   ```
   streamlit run app.py
   ```
5. On the app sidebar, input laptop specs and click **Prediksi Kebutuhan**.

## Notes
- If you plan to deploy on Streamlit Cloud, upload the folder and set the main file to `app.py`.
- The mapping from original dataset TypeName to categories is heuristic. You can refine rules in `train_model.py`.

## Credits
Dataset idea: Laptop Price Dataset (Kaggle) - https://www.kaggle.com/datasets/muhammetvarl/laptop-price
