Prepare the Dataset:

Organize MRI images into class-specific folders inside Training/ and Testing/.

Setup Environment:

python -m venv venv
# Activate the environment
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate
pip install -r requirements.txt


Train the Model:

python src/train.py

Trains the CNN on the Training/ dataset.

Saves the trained model and optional plots in saved_model/.

Evaluate & Plot Results:

python src/plot_results.py


Generates accuracy and loss plots.

Computes confusion matrix and classification report.
