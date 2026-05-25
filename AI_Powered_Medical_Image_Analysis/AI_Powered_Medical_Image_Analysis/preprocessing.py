import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

train_data = datagen.flow_from_directory(
    "dataset/train",
    target_size=(256, 256),
    color_mode="grayscale",
    batch_size=32,
    class_mode="binary"
)

print("Preprocessing completed successfully.")
