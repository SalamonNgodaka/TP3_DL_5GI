"""
TP3 - Convolutional Neural Networks and Computer Vision
ENSPY - 5GI
"""

import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

# ============================================
# PARTIE 1 : PRÉPARATION DES DONNÉES CIFAR-10
# ============================================

print("=" * 50)
print("PARTIE 1 : Chargement et préparation CIFAR-10")
print("=" * 50)

# 1. Charger le dataset CIFAR-10
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# Nombre de classes
NUM_CLASSES = 10
INPUT_SHAPE = x_train.shape[1:]  # (32, 32, 3)

# 2. Normaliser les pixels entre 0 et 1
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# 3. Convertir les labels en one-hot encoding
y_train_onehot = keras.utils.to_categorical(y_train, num_classes=NUM_CLASSES)
y_test_onehot = keras.utils.to_categorical(y_test, num_classes=NUM_CLASSES)

print(f"Shape x_train: {x_train.shape}")
print(f"Shape y_train (original): {y_train.shape}")
print(f"Shape y_train (one-hot): {y_train_onehot.shape}")
print(f"Classes: {NUM_CLASSES}")
print(f"Input shape: {INPUT_SHAPE}")

# Noms des classes CIFAR-10
class_names = ['avion', 'voiture', 'oiseau', 'chat', 'cerf',
               'chien', 'grenouille', 'cheval', 'bateau', 'camion']

# ============================================
# EXERCICE 1 : ARCHITECTURE CNN CLASSIQUE
# ============================================

print("\n" + "=" * 50)
print("EXERCICE 1 : Architecture CNN classique")
print("=" * 50)

def build_basic_cnn(input_shape, num_classes):
    """
    Construit un CNN simple avec 2 couches convolutionnelles
    """
    model = keras.Sequential([
        # Couche 1 : Convolution + MaxPooling
        keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                           input_shape=input_shape),
        keras.layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Couche 2 : Convolution + MaxPooling
        keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        keras.layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Couche 3 : Convolution optionnelle
        keras.layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        keras.layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Passage aux couches denses
        keras.layers.Flatten(),
        
        # Couche dense 1
        keras.layers.Dense(512, activation='relu'),
        keras.layers.Dropout(0.5),  # Pour éviter l'overfitting
        
        # Couche de sortie
        keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

# Construire et compiler le modèle
model_cnn = build_basic_cnn(INPUT_SHAPE, NUM_CLASSES)
model_cnn.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Afficher l'architecture
model_cnn.summary()

# Entraînement (avec validation)
print("\nEntraînement du CNN de base...")
history_cnn = model_cnn.fit(
    x_train, y_train_onehot,
    batch_size=64,
    epochs=10,
    validation_split=0.1,  # 10% pour validation
    verbose=1
)

# Évaluation sur le test set
print("\nÉvaluation sur le test set...")
test_loss, test_acc = model_cnn.evaluate(x_test, y_test_onehot, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")
print(f"Test loss: {test_loss:.4f}")

# ============================================
# EXERCICE 2 : BLOCS RÉSIDUELS (RESNETS)
# ============================================

print("\n" + "=" * 50)
print("EXERCICE 2 : Blocs résiduels (ResNets)")
print("=" * 50)

def residual_block(x, filters, kernel_size=(3, 3), stride=1):
    """
    Implémente un bloc résiduel simplifié
    """
    # Chemin principal
    y = keras.layers.Conv2D(filters, kernel_size, strides=stride, 
                           padding='same', activation='relu')(x)
    y = keras.layers.BatchNormalization()(y)
    y = keras.layers.Conv2D(filters, kernel_size, padding='same')(y)
    y = keras.layers.BatchNormalization()(y)
    
    # Connexion skip (identité)
    if stride > 1 or x.shape[-1] != filters:
        # Ajuster les dimensions si nécessaire
        x = keras.layers.Conv2D(filters, (1, 1), strides=stride)(x)
        x = keras.layers.BatchNormalization()(x)
    
    # Addition du chemin skip
    z = keras.layers.Add()([x, y])
    z = keras.layers.Activation('relu')(z)
    
    return z

# Construction d'un mini-ResNet
print("\nConstruction d'un mini-ResNet avec blocs résiduels...")
input_layer = keras.Input(shape=INPUT_SHAPE)

# Couche initiale
x = keras.layers.Conv2D(32, (3, 3), padding='same')(input_layer)
x = keras.layers.BatchNormalization()(x)
x = keras.layers.Activation('relu')(x)
x = keras.layers.MaxPooling2D(pool_size=(2, 2))(x)

# Blocs résiduels
x = residual_block(x, 32)
x = residual_block(x, 64, stride=2)  # Réduction dimensionnelle
x = residual_block(x, 64)

# Couches finales
x = keras.layers.GlobalAveragePooling2D()(x)
x = keras.layers.Dense(256, activation='relu')(x)
x = keras.layers.Dropout(0.5)(x)
output_layer = keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)

# Création du modèle
model_resnet = keras.Model(inputs=input_layer, outputs=output_layer)
model_resnet.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Afficher l'architecture
model_resnet.summary()

# Entraînement (rapide pour démonstration)
print("\nEntraînement rapide du mini-ResNet...")
history_resnet = model_resnet.fit(
    x_train[:10000], y_train_onehot[:10000],  # Sous-ensemble pour aller vite
    batch_size=64,
    epochs=5,
    validation_split=0.1,
    verbose=1
)

# ============================================
# VISUALISATION DES RÉSULTATS
# ============================================

def plot_training_history(history, title):
    """Visualise l'accuracy et la loss pendant l'entraînement"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title(f'{title} - Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss
    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title(f'{title} - Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(f'{title.lower().replace(" ", "_")}_history.png')
    plt.show()

# Visualiser les résultats
plot_training_history(history_cnn, "CNN de base")
if 'history_resnet' in locals():
    plot_training_history(history_resnet, "Mini ResNet")

# ============================================
# PRÉDICTIONS ET VISUALISATION
# ============================================

def visualize_predictions(model, x_test, y_test, num_images=10):
    """Visualise quelques prédictions"""
    # Prédictions
    predictions = model.predict(x_test[:num_images])
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = y_test[:num_images].flatten()
    
    # Affichage
    plt.figure(figsize=(15, 5))
    for i in range(num_images):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_test[i])
        plt.title(f"True: {class_names[true_classes[i]]}\nPred: {class_names[predicted_classes[i]]}")
        plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('predictions_examples.png')
    plt.show()

# Visualiser quelques prédictions
print("\nVisualisation de quelques prédictions...")
visualize_predictions(model_cnn, x_test, y_test, num_images=10)

# ============================================
# EXERCICE 3 : CONCEPTS AVANCÉS (RÉPONSES)
# ============================================

print("\n" + "=" * 50)
print("RÉPONSES AUX QUESTIONS THÉORIQUES")
print("=" * 50)

print("""
1. CONVOLUTION (∗) :
   - Rôle du filtre (kernel) : Extraire des caractéristiques locales (bords, textures)
   - Stride : Pas de déplacement du filtre (réduction dimensionnelle si >1)
   - Objectif : Apprendre des représentations hiérarchiques spatiales

2. POOLING :
   - Max Pooling : Prend la valeur maximale (bon pour préserver les features importantes)
   - Average Pooling : Prend la moyenne (plus doux, réduit le bruit)
   - Rôle : Réduction dimensionnelle et invariance aux translations mineures

3. IMAGE → CLASSIFICATION :
   - Les couches convolutionnelles extraient des features spatiales
   - Le Flatten layer transforme les features 3D en vecteur 1D
   - Les couches Dense utilisent ce vecteur pour la classification

4. RESIDUAL NETWORKS :
   - Problème : Vanishing/exploding gradients dans réseaux très profonds
   - Skip connections : Permettent au gradient de circuler directement
   - Avantage : Apprentissage d'identité plus facile, entraînement plus stable

5. SEGMENTATION (U-Net) :
   - Output : Masque de segmentation (pixel-wise classification)
   - Upsampling : Reconstruction de la résolution originale
   - Architecture en U : Encodeur (downsampling) + Décodeur (upsampling)

6. DÉTECTION D'OBJETS :
   - Bounding boxes : Coordonnées (x, y, largeur, hauteur)
   - YOLO/SSD : Prédiction simultanée classe + localisation
   - Sortie : [classe, x, y, w, h] pour chaque objet détecté
""")

# ============================================
# EXERCICE 4 : NEURAL STYLE TRANSFER (ÉBAUCHE)
# ============================================

print("\n" + "=" * 50)
print("EXERCICE 4 : Neural Style Transfer (conceptuel)")
print("=" * 50)

print("""
NEURAL STYLE TRANSFER - CONCEPTS :

1. VGG16 Pré-entraîné :
   - Modèle déjà entraîné sur ImageNet (1.2M images)
   - On utilise les couches intermédiaires comme extracteurs de features
   - Les poids sont figés (non entraînables)

2. Losses :
   - Content loss : Différence entre features de l'image générée et l'image de contenu
   - Style loss : Différence entre matrices de Gram des features (textures/couleurs)
   - Total loss = α × content_loss + β × style_loss

3. Processus :
   - Initialisation avec image bruit ou copie de l'image de contenu
   - Optimisation des pixels (pas des poids du réseau)
   - Utilisation de la descente de gradient sur l'image générée

Note : L'implémentation complète nécessite beaucoup de calculs GPU
et dépasse le cadre de ce TP pratique.
""")

# ============================================
# SAUVEGARDE ET CONCLUSION
# ============================================

# Sauvegarder les modèles
model_cnn.save('model_cnn_cifar10.h5')
print("\n✅ Modèle CNN sauvegardé: 'model_cnn_cifar10.h5'")

# Résumé des performances
print("\n" + "=" * 60)
print("RÉSUMÉ DES PERFORMANCES")
print("=" * 60)
print(f"CNN de base - Test Accuracy: {test_acc:.4f}")
print(f"Mini ResNet - Validation Accuracy finale: {history_resnet.history['val_accuracy'][-1]:.4f}")

print("\n✅ TP3 terminé avec succès!")
print("📊 Graphiques sauvegardés pour le rapport")
print("📁 Modèles sauvegardés sur disque")