from sklearn.metrics import confusion_matrix, accuracy_score
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("medical_ai_model.h5")

print("Evaluation script ready.")
