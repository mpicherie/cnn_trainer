import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

# ==========================================
# CONFIGURATION
# ==========================================
BASE_DIR = '.'
IMG_SIZE = (150, 150)
BATCH_SIZE = 32
RANDOM_SEED = 123
EPOCHS = 30

print("--- Préparation des données ---")

# Chargement des datasets
train_ds = tf.keras.utils.image_dataset_from_directory(
    BASE_DIR,
    validation_split=0.3,
    subset="training",
    seed=RANDOM_SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary',
    class_names=['cats', 'dogs']
)

val_and_test_ds = tf.keras.utils.image_dataset_from_directory(
    BASE_DIR,
    validation_split=0.3,
    subset="validation",
    seed=RANDOM_SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='binary',
    class_names=['cats', 'dogs']
)

# Séparation Validation / Test
val_batches = tf.data.experimental.cardinality(val_and_test_ds)
test_batches = val_batches // 3

test_ds = val_and_test_ds.take(test_batches)
val_ds = val_and_test_ds.skip(test_batches)

print(f"Train batches: {tf.data.experimental.cardinality(train_ds)}")
print(f"Validation batches: {tf.data.experimental.cardinality(val_ds)}")
print(f"Test batches: {tf.data.experimental.cardinality(test_ds)}")

# Optimisation et Normalisation
normalization_layer = layers.Rescaling(1./255)
AUTOTUNE = tf.data.AUTOTUNE

def prepare_ds(ds):
    return ds.map(lambda x, y: (normalization_layer(x), y)).cache().prefetch(buffer_size=AUTOTUNE)

train_ds = prepare_ds(train_ds)
val_ds = prepare_ds(val_ds)
test_ds = prepare_ds(test_ds)

print("\n--- Construction du modèle ---")

data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
])

model = models.Sequential([
    layers.Input(shape=(150, 150, 3)),
    data_augmentation,

    # Bloc Convolution 1
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    # Bloc Convolution 2
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    
    # Bloc Convolution 3
    layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    # Classification
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), # Valeur plus petite (défaut = 0.001)
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

print("\n--- Entraînement ---")

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stopping],
    verbose=1
)

# Visualisation des courbes
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']
epochs_range = range(len(acc))

plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Accuracy')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Loss')
plt.grid(True)

plt.tight_layout()
plt.show()

print("\n--- Évaluation Test Set ---")
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test Accuracy: {test_acc*100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

print("\n--- Test Manuel ---")
dossier_test_manuel = 'images_test'

if os.path.exists(dossier_test_manuel):
    images_a_tester = [f for f in os.listdir(dossier_test_manuel) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if images_a_tester:
        plt.figure(figsize=(15, 5))

        for i, nom_image in enumerate(images_a_tester):
            chemin_complet = os.path.join(dossier_test_manuel, nom_image)
            
            # Chargement et prétraitement
            img = tf.keras.utils.load_img(chemin_complet, target_size=IMG_SIZE)
            img_array = tf.keras.utils.img_to_array(img)
            img_array = tf.expand_dims(img_array, 0)
            img_array /= 255.0
            
            # Prédiction
            prediction = model.predict(img_array, verbose=0)
            score = float(prediction[0])
            
            label = "Chien" if score > 0.5 else "Chat"
            confiance = score * 100 if score > 0.5 else (1 - score) * 100
            
            # Affichage
            # Gestion dynamique de la grille d'affichage
            rows = (len(images_a_tester) + 5) // 6
            ax = plt.subplot(rows, min(len(images_a_tester), 6), i + 1)
            
            plt.imshow(img)
            plt.title(f"{label}\n{confiance:.1f}%")
            plt.axis("off")
            
            print(f"> {nom_image} : {label} ({confiance:.1f}%)")

        plt.tight_layout()
        plt.show()
    else:
        print(f"Le dossier '{dossier_test_manuel}' est vide.")
else:
    print(f"Le dossier '{dossier_test_manuel}' n'existe pas. Veuillez le créer pour tester vos images.")