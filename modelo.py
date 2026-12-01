import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications import MobileNetV2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# --- 1. Configuración de rutas (cambiar a configuración propia) ---
train_dir = "C:/Users/Andy/Desktop/Nueva carpeta/train"   
val_dir   = "C:/Users/Andy/Desktop/Nueva carpeta/val"     
test_dir  = "C:/Users/Andy/Desktop/Nueva carpeta/test"    

# --- 2. Configuración de hiperparámetros ---
img_size = (128, 128)  
batch_size = 8  
learning_rate = 0.0001
num_classes = 3  # CAMBIADO: 3 clases (cereales, frutas, verduras)

# --- 3. Data Augmentation más agresivo para training ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.3,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode='reflect'
)

val_test_datagen = ImageDataGenerator(rescale=1./255)

# --- 4. Generadores de datos ---
# CAMBIADO: class_mode='categorical' para 3 clases
train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',  # CAMBIADO de 'binary' a 'categorical'
    seed=42
)

val_gen = val_test_datagen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',  # CAMBIADO
    seed=42
)

test_gen = val_test_datagen.flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical',  # CAMBIADO
    shuffle=False
)

# --- 5. OPCIÓN A: Modelo CNN desde cero optimizado ---
def create_custom_model():
    model = models.Sequential([
        # Bloque 1
        layers.Conv2D(32, (3,3), padding='same', input_shape=(128, 128, 3)),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(32, (3,3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),
        
        # Bloque 2
        layers.Conv2D(64, (3,3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, (3,3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D(2,2),
        layers.Dropout(0.25),
        
        # Bloque 3
        layers.Conv2D(128, (3,3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.GlobalAveragePooling2D(),
        
        # Capas densas
        layers.Dense(64),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')  # CAMBIADO: 3 salidas con softmax
    ])
    return model

# --- 6. OPCIÓN B: Transfer Learning con MobileNetV2 (RECOMENDADO) ---
def create_transfer_learning_model():
    # Cargar modelo pre-entrenado
    base_model = MobileNetV2(
        input_shape=(128, 128, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Congelar primeras capas, dejar las últimas 20 entrenables
    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    
    # Crear modelo completo
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')  # CAMBIADO: 3 salidas con softmax
    ])
    
    return model

# --- 7. Seleccionar modelo (usa Transfer Learning para mejor precisión) ---
print("Creando modelo con Transfer Learning...")
model = create_transfer_learning_model()

# Para usar el modelo personalizado en su lugar:
# model = create_custom_model()

# --- 8. Compilación con optimizador personalizado ---
optimizer = Adam(learning_rate=learning_rate)

# CAMBIADO: loss a 'categorical_crossentropy' para multiclase
model.compile(
    optimizer=optimizer,
    loss='categorical_crossentropy',  # CAMBIADO de 'binary_crossentropy'
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc', multi_label=True)]  # AUC para multiclase
)

# --- 9. Callbacks para mejor entrenamiento ---
callbacks = [
    # Detener si no mejora
    EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True,
        verbose=1
    ),
    
    # Reducir learning rate si se estanca
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    ),
    
    # Guardar mejor modelo
    ModelCheckpoint(
        'mejor_modelo_3clases.h5',
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
]

# --- 10. Entrenamiento con más épocas (early stopping lo controlará) ---
print("\nIniciando entrenamiento...")
history = model.fit(
    train_gen,
    epochs=50,  
    validation_data=val_gen,
    callbacks=callbacks,
    verbose=1
)

# --- 11. Evaluación en test ---
print("\n" + "="*50)
print("EVALUACIÓN FINAL EN TEST SET:")
print("="*50)

# Evaluación básica
test_loss, test_acc, test_auc = model.evaluate(test_gen)
print(f"\nPrecisión en test: {test_acc*100:.2f}%")
print(f"AUC en test: {test_auc:.4f}")
print(f"Loss en test: {test_loss:.4f}")

# --- 12. Predicciones detalladas ---
print("\n" + "="*50)
print("PREDICCIONES DETALLADAS:")
print("="*50)

# Obtener predicciones
test_gen.reset()
predictions = model.predict(test_gen)
predicted_classes = np.argmax(predictions, axis=1)  # CAMBIADO: usar argmax para multiclase
true_classes = test_gen.classes

# Mapeo de clases
class_indices = train_gen.class_indices
idx_to_class = {v: k for k, v in class_indices.items()}
print(f"\nMapeo de clases: {class_indices}")

# Mostrar predicciones individuales
print("\nPredicciones por imagen:")
filenames = test_gen.filenames
for i in range(len(filenames)):
    true_label = idx_to_class[true_classes[i]]
    pred_label = idx_to_class[predicted_classes[i]]
    confidence = predictions[i][predicted_classes[i]] * 100  # CAMBIADO: obtener confianza correcta
    status = "✓" if true_label == pred_label else "✗"
    print(f"{status} {filenames[i]:40} | Real: {true_label:10} | Predicho: {pred_label:10} | Confianza: {confidence:.2f}%")

# --- 13. Matriz de confusión ---
cm = confusion_matrix(true_classes, predicted_classes)
print("\n" + "="*50)
print("MATRIZ DE CONFUSIÓN:")
print("="*50)
print("\nMatriz de Confusión (filas=real, columnas=predicho):")
print("         Cereales  Frutas  Verduras")
for i, clase in enumerate(['Cereales', 'Frutas  ', 'Verduras']):
    print(f"{clase}    {cm[i]}")

# Reporte de clasificación
print("\n" + "="*50)
print("REPORTE DE CLASIFICACIÓN:")
print("="*50)
# CAMBIADO: usar todas las clases presentes
all_class_names = [idx_to_class[i] for i in range(num_classes)]
print(classification_report(true_classes, predicted_classes, 
                           target_names=all_class_names,
                           zero_division=0))  # Evitar división por cero

# --- 14. Análisis adicional ---
print("\n" + "="*50)
print("ANÁLISIS POR CLASE:")
print("="*50)

# Calcular métricas por clase
for i in range(num_classes):
    clase = idx_to_class[i]
    # Imágenes de esta clase
    true_class_mask = (true_classes == i)
    pred_class_mask = (predicted_classes == i)
    
    # True positives, false positives, false negatives
    tp = np.sum((true_classes == i) & (predicted_classes == i))
    fp = np.sum((true_classes != i) & (predicted_classes == i))
    fn = np.sum((true_classes == i) & (predicted_classes != i))
    total_real = np.sum(true_classes == i)
    
    # Métricas
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"\n{clase}:")
    print(f"  - Total imágenes reales: {total_real}")
    print(f"  - Correctamente clasificadas: {tp}/{total_real}")
    print(f"  - Precisión: {precision:.2%}")
    print(f"  - Recall: {recall:.2%}")
    print(f"  - F1-Score: {f1:.2%}")

# --- 15. Técnica de Test Time Augmentation (TTA) para mejorar predicciones ---
print("\n" + "="*50)
print("TEST TIME AUGMENTATION (TTA):")
print("="*50)

def predict_with_tta(model, test_dir, n_augmentations=10):
    """Realiza múltiples predicciones con augmentation y promedia resultados"""
    tta_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1
    )
    
    all_predictions = []
    
    for i in range(n_augmentations):
        test_gen_tta = tta_datagen.flow_from_directory(
            test_dir,
            target_size=img_size,
            batch_size=1,
            class_mode='categorical',  # CAMBIADO
            shuffle=False,
            seed=i
        )
        preds = model.predict(test_gen_tta, verbose=0)
        all_predictions.append(preds)
    
    # Promediar predicciones
    avg_predictions = np.mean(all_predictions, axis=0)
    return avg_predictions

# Aplicar TTA
print("Aplicando TTA con 10 augmentations...")
tta_predictions = predict_with_tta(model, test_dir)
tta_predicted_classes = np.argmax(tta_predictions, axis=1)  # CAMBIADO: usar argmax

# Calcular precisión con TTA
tta_accuracy = np.mean(tta_predicted_classes == true_classes)
print(f"\nPrecisión con TTA: {tta_accuracy*100:.2f}%")
print(f"Mejora con TTA: {(tta_accuracy - test_acc)*100:+.2f}%")

# Mostrar predicciones TTA si hay cambios
print("\nCambios con TTA:")
changes = 0
for i in range(len(filenames)):
    if predicted_classes[i] != tta_predicted_classes[i]:
        changes += 1
        true_label = idx_to_class[true_classes[i]]
        pred_before = idx_to_class[predicted_classes[i]]
        pred_after = idx_to_class[tta_predicted_classes[i]]
        correct_before = "✓" if predicted_classes[i] == true_classes[i] else "✗"
        correct_after = "✓" if tta_predicted_classes[i] == true_classes[i] else "✗"
        print(f"  {filenames[i]:30} | Real: {true_label:10} | Sin TTA: {correct_before} {pred_before:10} | Con TTA: {correct_after} {pred_after:10}")

if changes == 0:
    print("  No hubo cambios en las predicciones con TTA")

# --- NUEVA SECCIÓN: Visualización de predicciones con matplotlib (del primer código) ---
print("\n" + "="*50)
print("VISUALIZACIÓN DE PREDICCIONES CON MATPLOTLIB:")
print("="*50)

# Crear un dataset de TensorFlow a partir del generador para usar take(1)
def create_tf_dataset_from_generator(generator):
    """Convierte un ImageDataGenerator a tf.data.Dataset"""
    dataset = tf.data.Dataset.from_generator(
        lambda: generator,
        output_types=(tf.float32, tf.float32),
        output_shapes=([None, img_size[0], img_size[1], 3], [None, num_classes])
    )
    return dataset

# Crear dataset de test
test_ds = create_tf_dataset_from_generator(test_gen)

# Tomar un batch y mostrar predicciones
for images, labels in test_ds.take(1):  # tomar un batch de test
    preds = model.predict(images)
    for i in range(min(5, len(images))):  # mostrar 5 ejemplos (o menos si hay menos imágenes)
        plt.figure(figsize=(8, 6))
        plt.imshow(images[i].numpy())
        plt.axis("off")
        pred_class = all_class_names[np.argmax(preds[i])]
        true_class = all_class_names[np.argmax(labels[i].numpy())]
        confidence = np.max(preds[i]) * 100
        
        # Color del título según si la predicción es correcta o no
        color = 'green' if pred_class == true_class else 'red'
        
        plt.title(f"Predicho: {pred_class} ({confidence:.2f}%) | Real: {true_class}", 
                 color=color, fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()

# --- 16. Gráficos del entrenamiento ---
print("\n" + "="*50)
print("GENERANDO GRÁFICOS DEL ENTRENAMIENTO:")
print("="*50)

# Crear figura con subgráficos
plt.figure(figsize=(20, 15))

# Gráfico 1: Precisión (Accuracy)
plt.subplot(2, 3, 1)
plt.plot(history.history['accuracy'], label='Precisión Entrenamiento', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Precisión Validación', linewidth=2)
plt.title('Evolución de la Precisión', fontsize=14, fontweight='bold')
plt.xlabel('Época')
plt.ylabel('Precisión')
plt.legend()
plt.grid(True, alpha=0.3)

# Gráfico 2: Pérdida (Loss)
plt.subplot(2, 3, 2)
plt.plot(history.history['loss'], label='Pérdida Entrenamiento', linewidth=2)
plt.plot(history.history['val_loss'], label='Pérdida Validación', linewidth=2)
plt.title('Evolución de la Pérdida', fontsize=14, fontweight='bold')
plt.xlabel('Época')
plt.ylabel('Pérdida')
plt.legend()
plt.grid(True, alpha=0.3)

# Gráfico 3: AUC
plt.subplot(2, 3, 3)
if 'auc' in history.history:
    plt.plot(history.history['auc'], label='AUC Entrenamiento', linewidth=2)
    plt.plot(history.history['val_auc'], label='AUC Validación', linewidth=2)
    plt.title('Evolución del AUC', fontsize=14, fontweight='bold')
    plt.xlabel('Época')
    plt.ylabel('AUC')
    plt.legend()
    plt.grid(True, alpha=0.3)

# Gráfico 4: Matriz de Confusión
plt.subplot(2, 3, 4)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=all_class_names, 
            yticklabels=all_class_names)
plt.title('Matriz de Confusión', fontsize=14, fontweight='bold')
plt.xlabel('Predicción')
plt.ylabel('Real')

# Gráfico 5: Learning Rate
plt.subplot(2, 3, 5)
if 'lr' in history.history:
    plt.plot(history.history['lr'], linewidth=2, color='red')
    plt.title('Evolución del Learning Rate', fontsize=14, fontweight='bold')
    plt.xlabel('Época')
    plt.ylabel('Learning Rate')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)

# Gráfico 6: Comparación de Métricas Finales
plt.subplot(2, 3, 6)
metrics = ['Precisión', 'AUC']
values = [test_acc, test_auc]
colors = ['skyblue', 'lightcoral']
bars = plt.bar(metrics, values, color=colors, alpha=0.7)
plt.title('Métricas Finales en Test', fontsize=14, fontweight='bold')
plt.ylabel('Valor')

# Añadir valores en las barras
for bar, value in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('graficos_entrenamiento.png', dpi=300, bbox_inches='tight')
plt.show()

# --- 17. Gráfico adicional: Distribución de clases ---
plt.figure(figsize=(15, 5))

# Distribución en entrenamiento
plt.subplot(1, 3, 1)
class_counts_train = [np.sum(train_gen.classes == i) for i in range(num_classes)]
plt.bar(all_class_names, class_counts_train, color='lightblue', alpha=0.7)
plt.title('Distribución - Entrenamiento', fontweight='bold')
plt.ylabel('Número de imágenes')
for i, count in enumerate(class_counts_train):
    plt.text(i, count + 0.1, str(count), ha='center', va='bottom')

# Distribución en validación
plt.subplot(1, 3, 2)
class_counts_val = [np.sum(val_gen.classes == i) for i in range(num_classes)]
plt.bar(all_class_names, class_counts_val, color='lightgreen', alpha=0.7)
plt.title('Distribución - Validación', fontweight='bold')
for i, count in enumerate(class_counts_val):
    plt.text(i, count + 0.1, str(count), ha='center', va='bottom')

# Distribución en test
plt.subplot(1, 3, 3)
class_counts_test = [np.sum(test_gen.classes == i) for i in range(num_classes)]
plt.bar(all_class_names, class_counts_test, color='lightcoral', alpha=0.7)
plt.title('Distribución - Test', fontweight='bold')
for i, count in enumerate(class_counts_test):
    plt.text(i, count + 0.1, str(count), ha='center', va='bottom')

plt.tight_layout()
plt.savefig('distribucion_clases.png', dpi=300, bbox_inches='tight')
plt.show()

# --- 18. Gráfico de comparación TTA vs Sin TTA ---
plt.figure(figsize=(10, 6))
comparison_data = [test_acc, tta_accuracy]
labels = ['Sin TTA', 'Con TTA']
colors = ['lightblue', 'lightgreen']

bars = plt.bar(labels, comparison_data, color=colors, alpha=0.7, width=0.6)
plt.title('Comparación: Precisión con y sin TTA', fontsize=14, fontweight='bold')
plt.ylabel('Precisión')
plt.ylim(0, 1.0)

# Añadir valores en las barras
for bar, value in zip(bars, comparison_data):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
             f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('comparacion_tta.png', dpi=300, bbox_inches='tight')
plt.show()

# --- 19. Guardar modelo final ---
model.save('modelo_final_3clases.h5')
print(f"\n✓ Modelo guardado como 'modelo_final_3clases.h5'")

# --- 20. Resumen de resultados ---
print("\n" + "="*50)
print("RESUMEN FINAL:")
print("="*50)
print(f"Clases detectadas: {', '.join(all_class_names)}")
print(f"Total imágenes de entrenamiento: {train_gen.samples}")
print(f"Total imágenes de validación: {val_gen.samples}")
print(f"Total imágenes de test: {test_gen.samples}")
print(f"Precisión en Test (sin TTA): {test_acc*100:.2f}%")
print(f"Precisión en Test (con TTA): {tta_accuracy*100:.2f}%")
print(f"AUC Score: {test_auc:.4f}")
print(f"Total de parámetros del modelo: {model.count_params():,}")
print(f"Épocas entrenadas: {len(history.history['loss'])}")
print(f"Mejor época de validación: {np.argmax(history.history['val_accuracy']) + 1}")
print(f"Mejor precisión de validación: {np.max(history.history['val_accuracy'])*100:.2f}%")

print("\n✓ Gráficos guardados como:")
print("  - graficos_entrenamiento.png")
print("  - distribucion_clases.png")
print("  - comparacion_tta.png")